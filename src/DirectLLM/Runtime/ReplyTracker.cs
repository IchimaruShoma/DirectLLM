using System.Text;
using DirectLLM.Runtime.Constraints;
using DirectLLM.Tokenizer;

namespace DirectLLM.Runtime;

/// <summary>What one reply of <see cref="Session.Generate"/> has said so far: whether it is reasoning
/// (<see cref="ReplyFraming.Track"/>), the grammar constraint that holds outside it, the text pieces of its tokens
/// and whether a stop string ended it. It sees each generated token once, in order; sampling and the KV cache are the
/// session's.</summary>
internal sealed class ReplyTracker
{
    private readonly StreamingDetokenizer _detok;
    private readonly IReadOnlyList<string> _stopStrings;
    private readonly StringBuilder _text = new();
    private readonly ReplyState _state;
    private readonly int _choiceEnd = -1;

    public ReplyTracker(BpeTokenizer tok, IChatTemplate template, IReadOnlyList<int> prompt, GenerationOptions options)
    {
        _detok = new StreamingDetokenizer(tok, options.RenderSpecial, options.RenderTokens);
        _stopStrings = options.StopStrings;
        _state = template.ReplyFraming.Track(tok, prompt);

        if (options.Choice is { } choice)
        {
            _choiceEnd = choice.EndToken;
            Constraint = new TokenConstraint(choice.Grammar, tok) { EndToken = choice.EndToken };
            return;
        }
        // A grammar constrains the answer, not the reasoning or the message headers. A reply that may still open its
        // think block (the prompt neither opened nor closed one) may start with <think>.
        if (options.Grammar is { } grammar)
        {
            Constraint = new TokenConstraint(grammar, tok)
            {
                Active = _state.InAnswer,
                ExtraToken = _state.ReasoningOpener,
            };
        }
    }

    /// <summary>The grammar constraint of the answer (<see cref="GenerationOptions.Grammar"/>) or of the whole generation
    /// (<see cref="GenerationOptions.Choice"/>), or null.</summary>
    public TokenConstraint? Constraint { get; }

    /// <summary>The next generated token (not an end-of-generation one): advances the constraint (which rests
    /// outside the answer), renders the token's text and cuts it at a stop string, which ends the reply
    /// (<paramref name="stop"/>). Think tags and the text between them are reasoning.</summary>
    public TokenPiece Push(int token, out bool stop)
    {
        ReplyPart part = _state.Push(token);
        if (_choiceEnd >= 0)
        {
            Constraint!.Accept(token);
        }
        else if (Constraint is { } constraint)
        {
            if (part == ReplyPart.Answer)
            {
                constraint.Accept(token);
            }
            constraint.Active = _state.InAnswer;
            constraint.ExtraToken = -1;
        }
        string piece = _detok.Push(token);
        stop = token == _choiceEnd && _choiceEnd >= 0;
        if (_stopStrings.Count > 0 && piece.Length > 0)
        {
            int before = _text.Length;
            _text.Append(piece);
            string all = _text.ToString();
            foreach (string s in _stopStrings)
            {
                int at = all.IndexOf(s, Math.Max(0, before - s.Length), StringComparison.Ordinal);
                if (at >= 0)
                {
                    piece = at > before ? all[before..at] : "";
                    stop = true;
                    break;
                }
            }
        }
        return new TokenPiece(token, piece, part == ReplyPart.Reasoning);
    }

    /// <summary>The text the detokenizer still holds (an incomplete character at the end), or null.</summary>
    public TokenPiece? Flush()
    {
        string tail = _detok.Flush();
        return tail.Length > 0 ? new TokenPiece(-1, tail, _state.InReasoning) : null;
    }
}
