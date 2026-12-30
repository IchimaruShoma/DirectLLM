using System.Text;

namespace DirectLLM.Tokenizer;

/// <summary>How a model tells its reasoning, its answer and its tool calls apart in a reply
/// (<see cref="IChatTemplate.ReplyFraming"/>): a think block in front of the answer (<see cref="ThinkTagFraming"/>), or
/// messages that each name their recipient (<see cref="ChannelFraming"/>). The session follows the generated tokens with
/// <see cref="Track"/>; the hosts read the text with the parser of the framing (<c>ReplyFormat</c> in
/// DirectLLM.Hosting).</summary>
internal abstract record ReplyFraming
{
    /// <summary>The state of a reply that starts after <paramref name="prompt"/>.</summary>
    public abstract ReplyState Track(BpeTokenizer tok, IReadOnlyList<int> prompt);

    /// <summary>A call is addressed to its tool before it starts, so a forced one must name the tool: an opening that
    /// left the name to the model could as well open an answer.</summary>
    public virtual bool AddressesCalls => false;

    /// <summary>Why a tool of the turn cannot be named <paramref name="name"/> (its calls could not be read), or
    /// null.</summary>
    public virtual string? RefuseToolName(string name) => null;

    /// <summary>The special token of a call that the model may start inside its reasoning, which ends the reasoning; null
    /// for none.</summary>
    public virtual string? CallInReasoning => null;

    /// <summary>The special token after which a forced call can follow a reply that ended inside its reasoning; null: such
    /// a reply, and an empty one, stay without a call.</summary>
    public virtual string? ReasoningEnd => null;
}

/// <summary>What a generated token belongs to.</summary>
internal enum ReplyPart
{
    /// <summary>Neither: the header or the end of a message.</summary>
    Frame,

    /// <summary>The reasoning, think tags included.</summary>
    Reasoning,

    /// <summary>The answer (or a call), which a grammar constrains.</summary>
    Answer,
}

/// <summary>Where a reply is, token by token.</summary>
internal abstract class ReplyState
{
    public abstract bool InReasoning { get; }

    /// <summary>The next token is part of the answer, so a grammar applies to it.</summary>
    public abstract bool InAnswer { get; }

    /// <summary>The reply's own marks ended it: nothing that follows is part of it.</summary>
    public virtual bool Ended => false;

    /// <summary>A token that may open the reasoning where the answer would start, or -1 (only before the first
    /// <see cref="Push"/>).</summary>
    public virtual int ReasoningOpener => -1;

    /// <summary>Follows the next generated token and says what it is part of.</summary>
    public abstract ReplyPart Push(int token);
}

/// <summary>A single leading think block, then the answer; calls are marked inside the answer.</summary>
internal sealed record ThinkTagFraming(string Open, string Close) : ReplyFraming
{
    public static ThinkTagFraming Default { get; } = new("<think>", "</think>");

    /// <summary>True if <paramref name="generationPrompt"/> leaves a think block open, so the reply starts inside
    /// it.</summary>
    public bool OpenAfter(string generationPrompt)
    {
        int open = generationPrompt.LastIndexOf(Open, StringComparison.Ordinal);
        return open >= 0 && open > generationPrompt.LastIndexOf(Close, StringComparison.Ordinal);
    }

    public override string? CallInReasoning => ChatTemplateBase.ToolCallOpen;

    public override ReplyState Track(BpeTokenizer tok, IReadOnlyList<int> prompt) => new State(tok.Find(Open) ?? -1, tok.Find(Close) ?? -1, prompt);

    private sealed class State : ReplyState
    {
        /// <summary>The prompt's last tokens searched for an open think block.</summary>
        private const int PromptWindow = 8;

        private readonly int _open, _close;
        private bool _reasoning;

        public State(int open, int close, IReadOnlyList<int> prompt)
        {
            (_open, _close) = (open, close);
            bool closedInPrompt = false;
            for (int i = prompt.Count - 1; i >= 0; i--)
            {
                if (prompt[i] == close || prompt[i] == open)
                {
                    closedInPrompt = prompt[i] == close;
                    _reasoning = !closedInPrompt;
                    break;
                }
                if (i < prompt.Count - PromptWindow)
                {
                    break;
                }
            }
            // A reply whose think block the prompt neither opened nor closed may start with the open tag.
            ReasoningOpener = !_reasoning && !closedInPrompt ? open : -1;
        }

        public override bool InReasoning => _reasoning;
        public override bool InAnswer => !_reasoning;
        public override int ReasoningOpener { get; }

        public override ReplyPart Push(int token)
        {
            if (token == _open || token == _close)
            {
                _reasoning = token == _open;
                return ReplyPart.Reasoning;
            }
            return _reasoning ? ReplyPart.Reasoning : ReplyPart.Answer;
        }
    }
}

/// <summary>What a message of a <see cref="ChannelFraming"/> reply is, by its recipient.</summary>
internal enum ReplyChannel
{
    Reasoning,
    Answer,

    /// <summary>A tool call: the recipient is the tool.</summary>
    Call,
}

/// <summary>A reply of one or more messages, each with a header that names its recipient:
/// <c>{MessageStart}{Role}[{RecipientPrefix}NAME]{BodyStart}body{end}</c>. The generation prompt ends inside the first
/// header, and an end token other than <see cref="TurnEnd"/> means that another message follows.</summary>
internal sealed record ChannelFraming : ReplyFraming
{
    /// <summary>The special token that starts a header, e.g. <c>&lt;|start|&gt;</c>.</summary>
    public required string MessageStart { get; init; }

    /// <summary>The model's own role in a header; a header of another role ends the reply.</summary>
    public required string Role { get; init; }

    /// <summary>What precedes the recipient in a header, e.g. <c> to=</c>.</summary>
    public required string RecipientPrefix { get; init; }

    /// <summary>The special token between the header and the body, e.g. <c>&lt;|message|&gt;</c>.</summary>
    public required string BodyStart { get; init; }

    /// <summary>The special tokens that end a message, <see cref="TurnEnd"/> included.</summary>
    public required IReadOnlyList<string> MessageEnds { get; init; }

    /// <summary>The message end that also ends the turn.</summary>
    public required string TurnEnd { get; init; }

    /// <summary>The recipients that are not tools.</summary>
    public required IReadOnlyDictionary<string, ReplyChannel> Recipients { get; init; }

    public override bool AddressesCalls => true;

    /// <summary>A longer recipient is not one.</summary>
    private const int MaxRecipient = 256;

    /// <summary>True if <paramref name="text"/> can be a recipient, or the start of one.</summary>
    public static bool IsRecipient(ReadOnlySpan<char> text) => text.Length <= MaxRecipient && !text.ContainsAny('\n', '<');

    public override string? RefuseToolName(string name) =>
        Recipients.ContainsKey(name.Trim()) ? "this model addresses its own messages to that name"
        : string.IsNullOrWhiteSpace(name) || name.Contains('\r') || !IsRecipient(name) ? $"this model addresses a tool by a name of one line, without '<', of at most {MaxRecipient} characters"
        : null;

    public override string? ReasoningEnd => MessageEnds.First(e => e != TurnEnd);

    /// <summary>What a message to <paramref name="recipient"/> is: any name not in <see cref="Recipients"/> is a tool;
    /// a header without a recipient addresses the user.</summary>
    public ReplyChannel ChannelOf(string recipient) =>
        recipient.Length == 0 ? ReplyChannel.Answer : Recipients.GetValueOrDefault(recipient, ReplyChannel.Call);

    /// <summary>The recipient of a complete header (the text between <see cref="MessageStart"/> and
    /// <see cref="BodyStart"/>), empty if it names none.</summary>
    public string RecipientOf(string header)
    {
        int at = header.IndexOf(RecipientPrefix, StringComparison.Ordinal);
        return at < 0 ? "" : header[(at + RecipientPrefix.Length)..].Trim();
    }

    /// <summary>The part of a generation prompt that belongs to the reply's first message: what follows its last
    /// <see cref="MessageStart"/>, or null if it opens none.</summary>
    public string? OpenHeader(string generationPrompt)
    {
        int at = generationPrompt.LastIndexOf(MessageStart, StringComparison.Ordinal);
        return at < 0 ? null : generationPrompt[(at + MessageStart.Length)..];
    }

    public override ReplyState Track(BpeTokenizer tok, IReadOnlyList<int> prompt) => new State(this, tok, prompt);

    /// <summary>A <see cref="ChannelCursor"/> fed with tokens.</summary>
    private sealed class State : ReplyState
    {
        private readonly BpeTokenizer _tok;
        private readonly ChannelCursor _at;
        private readonly Dictionary<int, string> _marks = [];

        public State(ChannelFraming framing, BpeTokenizer tok, IReadOnlyList<int> prompt)
        {
            (_tok, _at) = (tok, new ChannelCursor(framing));
            foreach (string mark in (string[])[framing.MessageStart, framing.BodyStart, .. framing.MessageEnds])
            {
                if (tok.Find(mark) is int id)
                {
                    _marks[id] = mark;
                }
            }
            int start = tok.Find(framing.MessageStart) ?? -1;
            int at = prompt.Count - 1;
            while (at >= 0 && prompt[at] != start)
            {
                at--;
            }
            for (int i = at; at >= 0 && i < prompt.Count; i++)
            {
                Push(prompt[i]);
            }
        }

        public override bool InReasoning => _at.InBody && _at.Channel == ReplyChannel.Reasoning;
        public override bool InAnswer => _at.InBody && _at.Channel != ReplyChannel.Reasoning;
        public override bool Ended => _at.Ended;

        public override ReplyPart Push(int token)
        {
            bool body = _marks.TryGetValue(token, out string? mark) ? _at.Mark(mark).Length > 0
                : _at.InBody || _at.Text(Encoding.UTF8.GetString(_tok.TokenBytes(token))).Length > 0;
            return !body ? ReplyPart.Frame : InReasoning ? ReplyPart.Reasoning : ReplyPart.Answer;
        }
    }
}

/// <summary>Where a <see cref="ChannelFraming"/> reply is: the one reading of its messages, which the session follows
/// by token and the reply parser by text. The framing's marks count only where the model wrote their special tokens
/// (<see cref="Mark"/>); the same characters written as ordinary text are text (<see cref="Text"/>), so an answer may
/// quote them.
///
/// Nothing the model says is lost: text where a header should be is an answer. A header of another role ends the
/// reply. A new cursor is inside an answer, as a prompt without messages is continued.</summary>
internal sealed class ChannelCursor(ChannelFraming framing)
{
    private enum Place
    {
        /// <summary>After <see cref="ChannelFraming.MessageStart"/>.</summary>
        Header,
        Body,

        /// <summary>After a message that does not end the turn.</summary>
        Between,
        Ended,
    }

    private readonly StringBuilder _pending = new();
    private Place _place = Place.Body;

    /// <summary>What the message is, while <see cref="InBody"/>.</summary>
    public ReplyChannel Channel { get; private set; } = ReplyChannel.Answer;

    public bool InBody => _place == Place.Body;

    /// <summary>The turn ended, or another role's began.</summary>
    public bool Ended => _place == Place.Ended;

    /// <summary>Follows ordinary text and returns what of it (and of text held as a possible header) is the message's
    /// body.</summary>
    public string Text(string text)
    {
        if (InBody || Ended || text.Length == 0)
        {
            return InBody ? text : "";
        }
        _pending.Append(text);
        string s = _pending.ToString();
        if (_place == Place.Between)
        {
            return string.IsNullOrWhiteSpace(s) ? "" : OpenBody(ReplyChannel.Answer, s);
        }
        if (!s.StartsWith(framing.Role, StringComparison.Ordinal))
        {
            if (!framing.Role.StartsWith(s, StringComparison.Ordinal))
            {
                _place = Place.Ended;
            }
            return "";
        }
        string rest = s[framing.Role.Length..];
        return IsRecipient(rest) ? "" : OpenBody(ReplyChannel.Answer, rest);
    }

    /// <summary>Follows a special token of the framing; returns its text if it is only text where it stands.</summary>
    public string Mark(string mark)
    {
        if (Ended)
        {
            return "";
        }
        if (mark == framing.MessageStart)
        {
            // Inside a message, its end was left out.
            _place = Place.Header;
            _pending.Clear();
            return "";
        }
        if (mark == framing.BodyStart)
        {
            if (InBody)
            {
                return mark;
            }
            string header = _pending.ToString();
            if (_place == Place.Header && !header.StartsWith(framing.Role, StringComparison.Ordinal))
            {
                _place = Place.Ended;
                return "";
            }
            return OpenBody(framing.ChannelOf(framing.RecipientOf(header)), "");
        }
        if (framing.MessageEnds.Contains(mark))
        {
            _place = mark == framing.TurnEnd ? Place.Ended : Place.Between;
            _pending.Clear();
            return "";
        }
        return Text(mark);
    }

    private string OpenBody(ReplyChannel channel, string text)
    {
        (_place, Channel) = (Place.Body, channel);
        _pending.Clear();
        return text;
    }

    /// <summary>True if <paramref name="text"/> is a recipient, or may be the start of one.</summary>
    private bool IsRecipient(string text) =>
        framing.RecipientPrefix.StartsWith(text, StringComparison.Ordinal) ||
        (text.StartsWith(framing.RecipientPrefix, StringComparison.Ordinal) && ChannelFraming.IsRecipient(text.AsSpan(framing.RecipientPrefix.Length)));
}
