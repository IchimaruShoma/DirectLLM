using System.Text;

namespace DirectLLM.Tokenizer;

/// <summary>A text as the pre-tokenizers read it: its code points and their classes (<see cref="UnicodeFlags"/>), by
/// position. A word is a substring of the text (<see cref="Slice"/>).</summary>
internal readonly struct CodePoints
{
    /// <summary>The code point past either end.</summary>
    public const int None = -1;

    private readonly string _text;
    private readonly int[] _values;
    private readonly int[] _offsets; // in UTF-16 units; one more, for the end
    private readonly byte[] _flags;

    public CodePoints(string text)
    {
        _text = text;
        _values = new int[text.Length];
        _offsets = new int[text.Length + 1];
        _flags = new byte[text.Length];
        int offset = 0;
        foreach (Rune r in text.EnumerateRunes())
        {
            _values[Count] = r.Value;
            _flags[Count] = UnicodeFlags.Get(r.Value);
            offset += r.Utf16SequenceLength;
            _offsets[++Count] = offset;
        }
    }

    public int Count { get; }

    /// <summary>The code point at <paramref name="i"/>, or <see cref="None"/>.</summary>
    public int this[int i] => (uint)i < (uint)Count ? _values[i] : None;

    /// <summary>The classes of the code point at <paramref name="i"/>; 0 past either end, and only there.</summary>
    public byte Flags(int i) => (uint)i < (uint)Count ? _flags[i] : (byte)0;

    /// <summary>The text from code point <paramref name="from"/> up to <paramref name="to"/>.</summary>
    public string Slice(int from, int to) => _text[_offsets[from].._offsets[to]];
}
