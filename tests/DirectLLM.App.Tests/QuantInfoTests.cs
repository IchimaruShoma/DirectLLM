using DirectLLM.App.Services;
using DirectLLM.App.Storage;
using DirectLLM.App.ViewModels;
using DirectLLM.Models;

namespace DirectLLM.App.Tests;

/// <summary>The quantization's explanation, and the names of model files.</summary>
public class QuantInfoTests
{
    private static readonly QuantMix Mix = new([new("Q4_K", 0.797), new("Q6_K", 0.2), new("F32", 0.003)], 4.89);

    private static CatalogEntry Entry(string quant, long size, string repo = "Qwen/Qwen3-8B-GGUF") => new()
    {
        Id = $"{repo}-{quant}", Name = "Qwen3-8B", Arch = "qwen3", Quant = quant, Rank = 1, Repo = repo, Revision = new string('a', 40),
        Files = [new CatalogFile { Path = $"Qwen3-8B-{quant}.gguf", Size = size, Sha256 = new string('0', 64), Header = "" }],
    };

    [Fact]
    public void AKnownTagHasEverySection()
    {
        var q4 = new Estimate { Entry = Entry("Q4_K_M", 58), Mix = Mix, TokensPerSecond = 60 };
        var q8 = new Estimate { Entry = Entry("Q8_0", 100), TokensPerSecond = 33 };
        QuantInfoViewModel info = QuantInfoViewModel.Of(q4, [q4, q8], rough: false);
        Assert.Equal("Q4_K_M: 4-bit K-quant, M (medium) mix", info.Title);
        Assert.Equal($"Q4_K_M · {4.9:0.0} bits/weight", info.Summary);
        Assert.Contains("scale and offset", info.Method);
        Assert.StartsWith($"80% Q4_K, 20% Q6_K; {4.9:0.0} bits/weight on average; ", info.File);
        Assert.Contains("at most 16 values", info.Cost);
        Assert.Equal("42% smaller than Q8_0; est. 60 against 33 tok/s on this PC", info.Comparison);
        Assert.Contains("rough est.", QuantInfoViewModel.Of(q4, [q4, q8], rough: true).Comparison);
        Assert.Contains("72% larger", QuantInfoViewModel.Of(q8, [q4, q8], rough: false).Comparison);
        Assert.False(QuantInfoViewModel.Of(q4, [q4], rough: false).HasComparison);

        // The same tag from another publisher, which cannot be planned: named by publisher, and no speeds.
        var other = new Estimate { Entry = Entry("Q4_K_M", 58, "bartowski/Qwen3-8B-GGUF"), Error = "no" };
        Assert.Equal("About the same size as Q4_K_M (bartowski)", QuantInfoViewModel.Of(q4, [q4, other], rough: false).Comparison);
    }

    [Theory]
    [InlineData("Q3_K_M")]
    [InlineData("Q6_K")]
    [InlineData("Q8_0")]
    public void NoOffsetWhereTheFormatHasNone(string quant) =>
        Assert.DoesNotContain("scale and offset", new QuantInfoViewModel(quant, null, 1).Method);

    [Fact]
    public void OtherTags()
    {
        var own = new QuantInfoViewModel("UD-Q4_K_XL", Mix, 1);
        Assert.Contains("its own mix", own.Method);
        Assert.DoesNotContain("suffix", own.Method);
        Assert.Contains("may use other types", own.Method);

        var full = new QuantInfoViewModel("BF16", null, 1);
        Assert.Contains("not quantized", full.Title);
        Assert.Contains("Nothing is lost", full.Cost);
        Assert.DoesNotContain("other types", full.Method);

        // An unknown tag: itself and what the file holds.
        var unknown = new QuantInfoViewModel("Q9_Z", Mix, 1);
        Assert.Equal("Q9_Z", unknown.Title);
        Assert.False(unknown.HasMethod);
        Assert.False(unknown.HasCost);
        Assert.Contains("80% Q4_K", unknown.File);

        Assert.Equal("Q4_K_M", new QuantInfoViewModel("Q4_K_M", null, 1).Summary); // the header was not read
    }

    /// <summary>A file whose tag names the type of only 63% of its weights: the method speaks of that type and says
    /// that others may be there, and This file lists them.</summary>
    [Fact]
    public void TheMethodIsOfTheTagsTypeNotOfTheWholeFile()
    {
        CatalogEntry q8 = Catalog.Embedded().Entries.Single(e => e.Name == "Qwen4-35B-A3B" && e.Quant == "Q8_0");
        using Gguf.GgufFile header = q8.OpenHeader();
        var info = new QuantInfoViewModel(q8.Quant, QuantMix.Of(header), q8.Size);
        Assert.StartsWith("In the type that the tag names, weights are ", info.Method);
        Assert.Contains("8-bit integers", info.Method);
        Assert.EndsWith("Some tensors in a file may use other types; “This file” shows which it has.", info.Method);
        Assert.StartsWith("63% Q8_0, 37% IQ4_NL; ", info.File);
        Assert.Equal(string.Join("\n", info.Title, info.Method, info.File, info.Cost), info.AccessibleText);
    }

    [Fact]
    public void VariantsWithTheSameTagAreComparedByPublisher()
    {
        Estimate Of(CatalogEntry e) => new() { Entry = e, TokensPerSecond = 10 };
        Estimate q8 = Of(Entry("Q8_0", 100)), a = Of(Entry("Q4_K_M", 50, "ggml-org/Qwen3-8B-GGUF")), b = Of(Entry("Q4_K_M", 60, "bartowski/Qwen3-8B-GGUF"));
        string[] lines = QuantInfoViewModel.Of(q8, [a, q8, b], rough: false).Comparison.Split('\n');
        Assert.StartsWith("100% larger than Q4_K_M (ggml-org);", lines[0]);
        Assert.StartsWith("67% larger than Q4_K_M (bartowski);", lines[1]);
        lines = QuantInfoViewModel.Of(a, [a, q8, b], rough: false).Comparison.Split('\n');
        Assert.StartsWith("50% smaller than Q8_0;", lines[0]);
        Assert.StartsWith("17% smaller than Q4_K_M (bartowski);", lines[1]);
    }

    [Fact]
    public void CopiesOfOneFileAreToldApartByFolder()
    {
        CatalogEntry q4 = Entry("Q4_K_M", 1);
        var names = new ModelNames { Match = _ => q4 };
        string a = Path.Combine("C:", "models", "m.gguf"), b = Path.Combine("D:", "backup", "m.gguf"), c = Path.Combine("E:", "models", "m.gguf");
        Assert.Equal("Qwen3-8B Q4_K_M (Qwen, models)", names.Label(a, [a, b]).Title);
        Assert.Equal("Qwen3-8B Q4_K_M (Qwen, backup)", names.Label(b, [a, b]).Title);
        // The folders have the same name: the full path.
        Assert.Equal($"Qwen3-8B Q4_K_M (Qwen, {Path.GetDirectoryName(c)})", names.Label(c, [a, c]).Title);
    }

    [Fact]
    public void ModelsAreNamedByTheCatalogAndTellApart()
    {
        CatalogEntry q4 = Entry("Q4_K_M", 1), q8 = Entry("Q8_0", 2), other = Entry("Q4_K_M", 3, "bartowski/Qwen3-8B-GGUF");
        var entries = new Dictionary<string, CatalogEntry> { ["q4"] = q4, ["q8"] = q8, ["other"] = other };
        var names = new ModelNames { Match = entries.GetValueOrDefault };
        Assert.Equal(new ModelLabel("Qwen3-8B", "Q4_K_M", "Qwen3-8B"), names.Label("q4", ["q4", "x/My-Q4_0.gguf"]));
        Assert.Equal("Qwen3-8B · Q4_K_M", names.Label("q4", ["q4"]).Line);
        Assert.Equal("Qwen3-8B Q4_K_M", names.Label("q4", ["q4", "q8"]).Line);
        Assert.Equal("Qwen3-8B Q4_K_M (Qwen)", names.Label("q4", ["q4", "q8", "other"]).Title);
        Assert.Equal("Qwen3-8B Q8_0", names.Label("q8", ["q4", "q8", "other"]).Title);
        Assert.Equal("My-Q4_0", names.Label("x/My-Q4_0.gguf", ["q4"]).Line);
    }

    [Fact]
    public async Task TheShellShowsTheCatalogNameAndKeepsThePath()
    {
        using var dir = new TempDir();
        string path = dir.File("Qwen3-8B-Q4_K_M.gguf");
        var shell = new ShellViewModel(new FakeEngineHost(), ImmediateDispatcher.Instance, new FakeDialogs(),
            new SettingsStore(Path.Combine(dir.Path, "settings.json")));
        shell.SetLibrary([new LibraryModel(path, 1, "qwen3", Entry("Q4_K_M", 1)), new LibraryModel(dir.File("My.gguf"), 1, "qwen3")]);
        await shell.UseAsync(path);
        Assert.Equal(("Qwen3-8B", "Q4_K_M", path), (shell.ModelName, shell.ModelTag, shell.ModelPath));
        Assert.Equal(["Qwen3-8B · Q4_K_M", "My"], shell.Choices.Select(c => c.Name));

        // A saved chat keeps the file name.
        var host = (FakeEngineHost)shell.Host;
        host.Script = [("Hello", false)];
        var chat = new ChatViewModel(new Conversation(), host, shell) { Input = "Hi" };
        await chat.SendCommand.ExecuteAsync(null);
        Assert.Equal("Qwen3-8B-Q4_K_M", chat.Conversation.Messages[1].Model);
    }
}
