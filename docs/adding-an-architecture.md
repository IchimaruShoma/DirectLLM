# Adding a model architecture

How to make DirectLLM load a new `general.architecture`. Read [`design.md`](design.md) first: [the block seam](design.md#the-block-seam-and-placement), [the weight manifest](design.md#planner-and-calibration) and [the chat pipeline](design.md#chat-pipeline). [`model-reference.md`](model-reference.md) has the math and GGUF layouts of the supported families, and [`roadmap.md`](roadmap.md#models) ranks the next ones by how much they change.

## What a family is

A family is one `IModelArchitecture` (`src/DirectLLM/Runtime/Architectures/`), listed in `ModelArchitectures.All`. The builder, the planner, the support check and the hosts ask it instead of testing the family. It answers for:

| Member | What it decides |
|---|---|
| `Name`, `GgufNames` | The display name and the `general.architecture` values it takes |
| `Configure(f, common)` | The full `ModelConfig` from the GGUF keys, on top of `ModelConfig.ReadCommon` |
| `CreateAttention`, `CreateFfn` | Each layer's blocks on the device the plan gives it (`onGpu`), from a `BlockBuild` (file, config, CPU backend, GPU backend, MoE state) |
| `CreateEmbedding`, `CreateHead` | The token embedding (always on the CPU) and the output head |
| `DescribeLayer`, `DescribeHead`, `DescribeGlobals` | The weight manifest: what the GPU build uploads, in upload order, with decode kernel counts, shape checks, session state and the layer's prefill stream parts. The planner, `ModelManifest.CheckGpu` and the arena simulation read only this |
| `GpuScratch` | The VRAM scratch buffers of the family's GPU parts |
| `ChatTemplate`, `DefaultSampling` | The chat format and the model card's sampling settings, with thinking on or off |
| `ExpertHitCurve`, `CpuExpertLayerSeconds`, `CreateRouterInput` | MoE only: the cache hit curve of the cost model and what the expert lookahead predicts from |
| `DecodeAttentionBytes`, `DmlKeyCapacity`, `PleRowsPerToken`, `MRopeAlignment` | Cost and capacity details where the family's attention differs |
| `CreateMtp`, `DescribeMtp`, `SpeculatesByDefault`, ... | Only for a model with a multi-token-prediction layer |

A layer is a body (the math) in a wrapper (the residual handling), on both devices. Choose the start by what differs:

- **A dense pre-norm transformer**: derive from `DenseArchitecture` (`DenseArchitectures.cs`). It builds the dense bodies under the pre-norm wrappers, writes the manifest and the scratch, and gives the CPU layers the prefill stream. You must give `Name`, `GgufNames`, `Style`, `ChatTemplate` and `DefaultSampling`; `LlamaArchitecture` has no more than that. `MuseGlimmerArchitecture` also overrides `Configure`, `CreateEmbedding` and `DecodeAttentionBytes`.
- **Another token mixer or a MoE FFN**: compose the bodies (`ICpuBody`, `IGpuBody`) under the pre-norm wrappers, as Qwen3.5 does (`QwenArchitecture.cs`).
- **Another residual**: write a wrapper over the same bodies, as Qwen4 does.

### What the dense blocks already do

Set these in `Style` or `Configure`. The blocks on both devices, the prefill stream and the manifest follow them.

| Switch | What it does |
|---|---|
| `AttentionStyle.QkNorm`, `Bias`, `Interleaved` | Norms of Q and K; q/k/v biases; RoPE on adjacent pairs (ggml's NORM mode) instead of NEOX's halves |
| `AttentionStyle.QueryScale` | An attention scale other than 1/sqrt(head_dim), folded into Q |
| `AttentionStyle.SeparateGate` | A sigmoid gate on the attention's output, from a matrix of its own (`attn_gate.weight`) |
| `RopeFreqFactors` | A divisor per RoPE pair; `DenseArchitecture` reads it from `rope_freqs.weight` |
| `SlidingWindow`, `SlidingLayers` | Layers that read only the last keys, with a KV cache trimmed to them |
| `RopeLayers` | Which layers rotate Q and K |
| `PostNormEps` | An RMSNorm on each block's output before it joins the residual |
| `LogitScale`, `LogitSoftcap` | `LogitTransform` on the logits, on the CPU whichever device ran the head |

`CpuNormedEmbedding` wraps the embedding for a family that normalizes it.

## Steps

Each step names its files and the tests that prove it. Do them in this order: the CPU path is the reference for the GPU one, and the steps after 5 need a model that computes the right logits. The tokenizer and the template (6, 7) can also be done on their own.

### 1. The graph, on paper

Read the family's `src/models/<name>.cpp` in llama.cpp and the GGUF's header (`dllm inspect -m model.gguf --all`). Write the keys, tensors and per-layer math into [`model-reference.md`](model-reference.md). Look for constants that llama.cpp has in code and the GGUF has not, such as an epsilon.

### 2. Config and registration

- `Model/ModelConfig.cs`: a field per new property, or a record of its own (as `Qwen4Config`) for more than a few. Shape checks go in `Validated`.
- `Runtime/Architectures/<Family>Architecture.cs`: `Configure`. Reject what the blocks do not implement with a `NotSupportedException` that names the key or tensor. A file must never load and run without one of its parts.
- `IModelArchitecture.cs`: add the class to `ModelArchitectures.All`.

Tests: `ArchitectureTests` (the supported names, the error text, the template and sampling), and a config test of your own: defaults of absent keys, and one rejected file per check (see `MuseGlimmerTests.ReadsTheConfig` and `RejectsWhatTheBlocksDoNotRun`).

### 3. A synthetic model

`tests/DirectLLM.Tests/TestSupport/SyntheticModels.cs`: a small GGUF of the family with random weights, listed in `All`. It runs in CI with no download, llama.cpp can run it too, and it is the only small model when the family has none. Write it before the kernels.

- Choose the scales so that every new term matters: a norm's input near its epsilon, a gate that is not always open, logits near their cap. Otherwise a missing term passes.
- Add a second model with the real attention shape (query heads per KV head, head dim). The attention kernel depends on it, so a model of 4 small heads tests other kernels than the real file runs.
- Add an F32 twin of each. With quantized weights llama.cpp rounds the activations to int8, and that noise hides small mistakes. In F32 two correct engines agree to a mean KL of about 1e-6.

Tests: `SyntheticModelTests` runs every model in `All`; add the row to `ResolvesTheFamily`.

### 4. CPU blocks

`Cpu/CpuBlocks.cs` (dense bodies), `Cpu/CpuPreNormBlock.cs` (wrapper), `Cpu/CpuOps.cs`. A new operation gets its CPU implementation first.

Tests: teacher-forced logits of the synthetic models against `llama-perplexity`, at batches of 1, a few and many tokens, and greedy text against `llama-simple` (`MuseGlimmerTests.TeacherForcedLogits`, `GreedyMatchesLlamaSimple`). The logits are the check; greedy text alone is a smoke test. `ParityTests.ReferenceFile(..., byContent: true)` keeps the references of synthetic models between runs.

### 5. GPU blocks

- **Kernels.** `Gpu/GpuBlocks.cs`, `Gpu/GpuPreNormBlock.cs`, `Gpu/GpuKernels*.cs`, and shaders in `Gpu/Shaders/`, listed in the [kernel table](design.md#kernel-table). Prefer a define on an existing shader to a new file.
- **Attention shape.** Check that the fast kernels cover the family's: `GpuKernels.GroupedShape` and `AttnTileConfig.Covers`. `PrefillAttention.OwnKernelFor` chooses between them, for decode too. A shape neither covers runs the slow per-head kernel, silently. `GpuBench attndecode` and `attntile` time the kernels.
- **Every attention path.** A change to what a query reads needs the per-head, grouped, tiled and DirectML paths.
- **Precompiling.** Kernel variants that a prompt reaches late must be built at load, as `GpuKernels.PrepareWindowedAttention` does. Ask by the config, not by the GPU layers: the prefill stream runs the CPU layers with the same kernels.
- **Manifest.** Each GPU part declares its weights (`WeightSpec`: name, role, form), kernel count and scratch next to its constructor. `DescribeLayer` composes them as `CreateAttention` and `CreateFfn` build them. What a config switch adds must be declared by the same switch.
- **Prefill stream.** It runs the family's own dense blocks. `DenseArchitecture` declares it; a family with a `DescribeLayer` of its own over the dense blocks passes `StreamedLayer.TryCreate(f, c, layer)` to the `LayerManifest`.

Tests: the kernels against a CPU reference (`WindowedAttentionChecks`), the synthetic models against llama.cpp in every kernel path, with layers on the GPU, on the CPU and streamed (`MuseGlimmerGpuChecks`). Write them as `<X>Checks` with a GPU and a WARP subclass. Let each case assert which kernel its batches take: a forced path can fall back to another without a sign. After loading, `GpuModel.LoadWarnings` compares the arena with the manifest.

### 6. Tokenizer

Only GPT-2 byte-level BPE vocabularies are supported. For a new `tokenizer.ggml.pre`, add a line to the table in `Tokenizer/BpeTokenizer.cs`: the splitter, `ignore_merges` and whether BOS is added. If no splitter fits, write one over `CodePoints`, as `O200kPreTokenizer`.

- Character classes come from llama.cpp's tables, not from .NET, whose Unicode version differs. A new class needs a flag in `tools/gen_unicode_flags.py`, which writes `UnicodeFlags.Data.cs`.
- `tests/DirectLLM.Tests/Data/gen_tokenizer_data.py` writes `tokenizer_<name>.json` with `llama-tokenize`. Use a llama.cpp build with every fix to the pre-tokenizer, and add texts for its special cases.

Tests: a splitter test with hand-written cases (`O200kPreTokenizerTests`), `TokenizerTests`, and a row in `TagInjectionTests.PlainTextMatchesEncodeWithoutSpecials`.

### 7. Chat format

- **Template.** A class in `Tokenizer/ChatTemplates/` deriving from `ChatTemplateBase`, with a `ChatTemplateKind` name, listed in `ChatTemplate.All` and returned by the architecture. If versions of the model differ, tell them apart by the GGUF's template source. Add the Jinja source to `tests/DirectLLM.Tests/Data/templates` and its cases to `gen_chat_templates.py`, which writes `chat_templates.json`.
- **Reasoning effort.** List the template's levels in `Efforts` and set `DefaultEffort`. `SettleEffort` in the base class maps the rest, and every API, the CLI and the app read efforts the same way. Decide what `off` renders if the model has no off.
- **Reply framing.** `ReplyFraming` (`Tokenizer/ReplyFraming.cs`) says how a reply separates reasoning, answer and calls. `ThinkTagFraming` and `ChannelFraming` exist. A third one needs its `Track`, and in `Hosting/Chat` a `ReplyFormat` with a `ReplyReader`, listed in `ReplyFormat.For`. The session reads tokens and the hosts read text, so both must follow the same rules. The gate of forced calls follows the framing by itself.
- **Tool calls.** For a new syntax: a value in `ToolCallSyntax`, a `ToolCallParser` class in `Hosting/Chat`, listed in `ToolCallParser.For`, and the opening of a forced call (`ChatTemplateBase.ForcedToolCall`). If the format cannot carry every tool name, refuse the others in `ReplyFraming.RefuseToolName`.
- **Sampling.** A preset in `SamplingOptions`, from the model card or the GGUF's `general.sampling.*` keys.

Tests: `ChatTemplateGoldenTests`, `ChatTemplateFormatTests` (syntax, forced call, efforts), `ReplyTrackerTests`, and in `DirectLLM.Server.Tests` the parser (`ToolCallParserTests`, `ChannelParserTests`), `ForcedCallTests` and a pipeline test of the family (`MuseGlimmerPipelineTests`). The pipeline test should cover a second turn that continues the cached tokens, each `tool_choice`, and the app's own tools.

### 8. Session state

Only for a family that keeps something other than every row of K and V. `IKvLayer` (`Model/Blocks.cs`) is the contract: how far back the layer can go (`RestorableLength`), and its state saved and loaded. `KvWindow` holds the rules of a sliding window, `CheckpointRing` those of recurrent states.

Test every way a session moves, against a session that never did: long conversations, going back a little and too far, restoring a snapshot, the disk prefix cache, a cancelled pass, a failed submission (`WindowedKvTests`, `WindowedKvPrefixTests`; `SessionTests` for recurrent models). Compare bit for bit with the same batches. `WindowRows` makes small models drop rows.

### 9. Planner

- `DecodeAttentionBytes`: the K and V bytes a decoded token reads.
- `ModelInventory.SessionBytes`: the session state in VRAM.
- `PlacementSolver.StreamCost` and `PlacementSolver.Prefill.cs`: the FLOPs of a new matrix and the keys a batch reads.

Compare `dllm plan` with `dllm dev ctxbench` on the real file, at short and at full context.

Tests: a planner test on a synthetic inventory (`WindowedPlannerTests`), added to `GoldenPlanTests.Models` if the family brings a new decision. The golden plans of the other models must not change.

### 10. The real file

- `TestSupport/TestModels.cs`: the path, in the tier it belongs to. A small model also goes in the lists of [`reference.md`](reference.md#tests).
- Parity against llama.cpp on the CPU and the GPU, with `ParityBounds`: a row in `DenseFamilyTests` for a small dense model. For a big one, a `Huge` test with a `HugeModel` name (`TestSupport/Slow.cs`) and a `huge-<family>` chunk in `tools/run-slow-tests.ps1`. The text must be longer than any window or range the model switches at.
- The bounds come from llama.cpp against itself, with flash attention on and off.

### 11. Hosts, catalog and docs

- `src/DirectLLM.Models/catalog-sources.json`, then `dllm dev catalog` for `catalog.json` ([commands](reference.md#commands)). Tests: `CatalogTests` and `RecommenderTests`, which show whether the model displaces another pick.
- `ModelReference.cs` in `DirectLLM.Models` if the repository has side files that are not the model, such as a draft model. For a text-only family, check that an mmproj beside the model is ignored.
- `Engine.Vision.cs`, for a family with images: the error for a text-only model names the families that read images.
- `CliOptions.cs` and the app's `Resources.resw` files (four languages) if the reasoning levels need other words.
- Docs: `model-reference.md`; a section, the goals list and the limits in `design.md`; measurements in `decisions.md`; the model lists and the test tables in `reference.md`; `app.md`; the three READMEs, and the package texts in `src/DirectLLM` and `src/DirectLLM.Cli` (`README.md`, `.csproj`).

## Pitfalls

- **Two engines that round differently.** llama.cpp's CPU rounds activations to int8 for quantized weights, and so do our CPU path and most prefill GEMMs. GPU batches of up to 4 tokens run matvecs, which do not. Before you look for a bug in a quantized comparison, run the F32 twin, and llama.cpp against itself.
- **One position proves nothing.** Rounding can move a single position far, and a wrong state can leave it alone. Compare many positions, or the same batches bit for bit.
- **DirectML computes attention in fp16.** Large attention scores and padded keys behave differently there. Force it with `kernel=attn-prefill:dml` in a test with the family's largest scores.
- **A state that moves before the pass has run.** If a layer moves its rows in the same command list as the pass, a failed pass discards the move but not the bookkeeping. `KvCache.Stage` submits the moves at once.
- **Trimmed replies.** If the template renders a past reply differently from what the model wrote, even by one space, the next turn does not match the cache and reads the prompt again. `ReplyFormat.KeepsText` keeps the text as generated.
- **Marks that are text.** Message marks count only as special tokens. An answer or an argument may quote them.
- **Lists of formats in a host.** A host that names call syntaxes or families leaves the new one out without an error. Ask the template.

## Checks before a pull request

- `dllm dev parity`, or the family's parity test, on the CPU and the GPU.
- `dllm plan` on the real file: the GPU layers, the VRAM figures and the estimate are plausible. `dllm run --verbose` loads without manifest warnings.
- A chat of several turns in `dllm run`, and with tools through the server and in the app.
- `tools/run-slow-tests.ps1`: the `fast` and `warp` chunks and the family's own.
