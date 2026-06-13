const GPU_SPECS = {
  h100: { name: "H100 SXM", tflops: 989, memoryGb: 80 },
  h200: { name: "H200 SXM", tflops: 989, memoryGb: 141 },
  b200: { name: "B200 SXM", tflops: 2250, memoryGb: 192 },
  a100: { name: "A100 80GB", tflops: 312, memoryGb: 80 },
};

const PRECISION_FORMATS = {
  fp32: { label: "FP32", bytes: 4 },
  bf16: { label: "FP16/BF16", bytes: 2 },
  fp8: { label: "FP8", bytes: 1 },
  mxfp8: { label: "MXFP8", bytes: 1, requiresBlackwell: true },
  int8: { label: "INT8", bytes: 1 },
  q4: { label: "Q4 / INT4", bytes: 0.5 },
  nvfp4: { label: "NVFP4", bytes: 0.5, requiresBlackwell: true },
};

const MIXER_LABELS = {
  full: "Full attention",
  sliding: "Sliding window",
  nsa: "DeepSeek NSA",
  gated_attention: "Gated attention",
  linear: "Linear attention",
  gated_linear: "Gated linear attention",
  gated_delta: "Gated DeltaNet",
  mamba2: "Mamba2 / Nemotron-H SSM",
};

const MIXER_VALUES = Object.keys(MIXER_LABELS);
const NON_MAMBA_MIXERS = new Set(["full", "sliding", "nsa", "gated_attention", "linear", "gated_linear", "gated_delta"]);
const WINDOW_MIXERS = new Set(["sliding", "nsa"]);
const LINEAR_STATE_MIXERS = new Set(["linear", "gated_linear", "gated_delta", "mamba2"]);

const PRESETS = {
  llama: {
    layers: 80,
    dModel: 8192,
    vocabSize: 128000,
    seqLen: 8192,
    batchSize: 1,
    servingBatchSize: 1,
    trainTokens: 15000000000000,
    sequenceMixer: "full",
    secondaryMixer: "sliding",
    primaryLayerRatio: 100,
    attentionType: "gqa",
    numHeads: 64,
    numKvHeads: 8,
    headDim: 128,
    mlaLatentDim: 1024,
    attentionWindow: 8192,
    nsaSelectedBlocks: 16,
    nsaBlockSize: 64,
    nsaCompressedTokens: 256,
    stateDim: 128,
    mambaExpansion: 2,
    convKernel: 4,
    rope: true,
    qkNorm: false,
    bias: false,
    normType: "rms",
    mlpType: "swiglu",
    ffnMultiplier: 2.67,
    numExperts: 8,
    activeExperts: 2,
    expertMultiplier: 1,
    tieEmbeddings: true,
    includeLogits: true,
    checkpointing: true,
    recomputeMode: "selective",
    activationPartitioning: true,
    sequenceParallel: true,
    flashAttention: true,
    gradAccumSteps: 8,
    dpSize: 128,
    tpSize: 8,
    ppSize: 1,
    cpSize: 1,
    epSize: 1,
    zeroStage: "fsdp",
    paramPersistencePct: 8,
    gradBucketGb: 2,
    allGatherBucketGb: 2,
    workspaceGb: 6,
    cudaReservePct: 8,
    fragmentationPct: 5,
    offloadOptimizer: false,
    offloadParams: false,
    weightFormat: "bf16",
    servingWeightFormat: "bf16",
    kvBytes: 2,
    optimizer: "adamw",
    gpu: "h100",
    gpuCount: 1024,
    mfu: 38,
  },
  moe: {
    layers: 94,
    dModel: 4096,
    vocabSize: 151936,
    seqLen: 32768,
    batchSize: 1,
    servingBatchSize: 1,
    trainTokens: 15000000000000,
    sequenceMixer: "nsa",
    secondaryMixer: "full",
    primaryLayerRatio: 75,
    attentionType: "gqa",
    numHeads: 64,
    numKvHeads: 4,
    headDim: 128,
    mlaLatentDim: 512,
    attentionWindow: 32768,
    nsaSelectedBlocks: 16,
    nsaBlockSize: 64,
    nsaCompressedTokens: 512,
    stateDim: 128,
    mambaExpansion: 2,
    convKernel: 4,
    rope: true,
    qkNorm: true,
    bias: false,
    normType: "rms",
    mlpType: "moe",
    ffnMultiplier: 0.375,
    numExperts: 128,
    activeExperts: 8,
    expertMultiplier: 0.375,
    tieEmbeddings: true,
    includeLogits: true,
    checkpointing: true,
    recomputeMode: "selective",
    activationPartitioning: true,
    sequenceParallel: true,
    flashAttention: true,
    gradAccumSteps: 16,
    dpSize: 64,
    tpSize: 8,
    ppSize: 2,
    cpSize: 1,
    epSize: 8,
    zeroStage: "fsdp",
    paramPersistencePct: 6,
    gradBucketGb: 2,
    allGatherBucketGb: 2,
    workspaceGb: 8,
    cudaReservePct: 10,
    fragmentationPct: 6,
    offloadOptimizer: false,
    offloadParams: false,
    weightFormat: "bf16",
    servingWeightFormat: "bf16",
    kvBytes: 2,
    optimizer: "adamw",
    gpu: "h200",
    gpuCount: 1024,
    mfu: 35,
  },
  small: {
    layers: 24,
    dModel: 2048,
    vocabSize: 50000,
    seqLen: 4096,
    batchSize: 8,
    servingBatchSize: 1,
    trainTokens: 300000000000,
    sequenceMixer: "full",
    secondaryMixer: "sliding",
    primaryLayerRatio: 100,
    attentionType: "mha",
    numHeads: 16,
    numKvHeads: 16,
    headDim: 128,
    mlaLatentDim: 256,
    attentionWindow: 4096,
    nsaSelectedBlocks: 8,
    nsaBlockSize: 64,
    nsaCompressedTokens: 128,
    stateDim: 64,
    mambaExpansion: 2,
    convKernel: 4,
    rope: true,
    qkNorm: false,
    bias: true,
    normType: "rms",
    mlpType: "gelu",
    ffnMultiplier: 4,
    numExperts: 4,
    activeExperts: 1,
    expertMultiplier: 1,
    tieEmbeddings: false,
    includeLogits: true,
    checkpointing: false,
    recomputeMode: "none",
    activationPartitioning: false,
    sequenceParallel: false,
    flashAttention: true,
    gradAccumSteps: 1,
    dpSize: 8,
    tpSize: 1,
    ppSize: 1,
    cpSize: 1,
    epSize: 1,
    zeroStage: "ddp",
    paramPersistencePct: 0,
    gradBucketGb: 1,
    allGatherBucketGb: 1,
    workspaceGb: 3,
    cudaReservePct: 8,
    fragmentationPct: 5,
    offloadOptimizer: false,
    offloadParams: false,
    weightFormat: "bf16",
    servingWeightFormat: "bf16",
    kvBytes: 2,
    optimizer: "adamw",
    gpu: "a100",
    gpuCount: 64,
    mfu: 32,
  },
};

const form = document.querySelector("#calculator");
const fields = Object.fromEntries([...form.elements].filter((el) => el.name).map((el) => [el.name, el]));
const themeToggle = document.querySelector("#theme-toggle");

function applyTheme(theme) {
  const isDark = theme === "dark";
  document.documentElement.dataset.theme = isDark ? "dark" : "light";
  themeToggle.textContent = isDark ? "Light mode" : "Dark mode";
  themeToggle.setAttribute("aria-pressed", String(isDark));
  localStorage.setItem("llm-calculator-theme", isDark ? "dark" : "light");
}

const savedTheme = localStorage.getItem("llm-calculator-theme");
const preferredTheme = window.matchMedia && window.matchMedia("(prefers-color-scheme: dark)").matches ? "dark" : "light";
applyTheme(savedTheme || preferredTheme);

function numeric(name) {
  return Number(fields[name].value) || 0;
}

function checked(name) {
  return fields[name].checked;
}

function choice(name) {
  return fields[name].value;
}

function isBlackwellGpu() {
  return choice("gpu") === "b200";
}

function precisionFormat(name) {
  const key = choice(name);
  return PRECISION_FORMATS[key] || PRECISION_FORMATS.bf16;
}

function selectedActiveMixers() {
  const ratio = clampRatio(numeric("primaryLayerRatio"));
  const mixers = [];
  if (ratio > 0) mixers.push(choice("sequenceMixer"));
  if (ratio < 1) mixers.push(choice("secondaryMixer"));
  return mixers.length ? mixers : [choice("sequenceMixer")];
}

function usesAny(mixers, values) {
  return mixers.some((mixer) => values.has(mixer));
}

function setFieldEnabled(name, enabled) {
  const field = fields[name];
  if (!field) return;
  field.disabled = !enabled;
  const label = field.closest("label");
  if (label) label.classList.toggle("is-disabled", !enabled);
}

function normalizeMixerSelection() {
  const ratio = clampRatio(numeric("primaryLayerRatio"));
  fields.secondaryMixer.disabled = ratio >= 1;
  fields.secondaryMixer.closest("label")?.classList.toggle("is-disabled", ratio >= 1);
  fields.sequenceMixer.disabled = ratio <= 0;
  fields.sequenceMixer.closest("label")?.classList.toggle("is-disabled", ratio <= 0);

  if (ratio > 0 && ratio < 1 && choice("sequenceMixer") === choice("secondaryMixer")) {
    fields.secondaryMixer.value = MIXER_VALUES.find((value) => value !== choice("sequenceMixer")) || "sliding";
  }

  [...fields.secondaryMixer.options].forEach((option) => {
    option.disabled = ratio > 0 && ratio < 1 && option.value === choice("sequenceMixer");
  });
  [...fields.sequenceMixer.options].forEach((option) => {
    option.disabled = ratio > 0 && ratio < 1 && option.value === choice("secondaryMixer");
  });
}

function updateMechanismControls() {
  const mixers = selectedActiveMixers();
  const hasNonMamba = usesAny(mixers, NON_MAMBA_MIXERS);
  const hasNsa = mixers.includes("nsa");
  const hasWindow = usesAny(mixers, WINDOW_MIXERS);
  const hasLinearOrSsm = usesAny(mixers, LINEAR_STATE_MIXERS);
  const hasMamba = mixers.includes("mamba2");
  const hasQkNormPath = mixers.some((mixer) => ["full", "sliding", "nsa", "gated_attention"].includes(mixer));

  ["attentionType", "numHeads", "headDim", "bias"].forEach((name) => setFieldEnabled(name, hasNonMamba));
  setFieldEnabled("numKvHeads", hasNonMamba && choice("attentionType") !== "mqa");
  setFieldEnabled("mlaLatentDim", hasNonMamba && choice("attentionType") === "mla");
  setFieldEnabled("attentionWindow", hasWindow);
  ["nsaSelectedBlocks", "nsaBlockSize", "nsaCompressedTokens"].forEach((name) => setFieldEnabled(name, hasNsa));
  setFieldEnabled("stateDim", hasLinearOrSsm);
  ["mambaExpansion", "convKernel"].forEach((name) => setFieldEnabled(name, hasMamba));
  setFieldEnabled("rope", hasNonMamba);
  setFieldEnabled("qkNorm", hasQkNormPath);
}

function updateMlpControls() {
  const isMoe = choice("mlpType") === "moe";
  ["numExperts", "activeExperts", "expertMultiplier"].forEach((name) => setFieldEnabled(name, isMoe));
  setFieldEnabled("ffnMultiplier", !isMoe);
}

function updatePrecisionControls() {
  const blackwell = isBlackwellGpu();
  ["weightFormat", "servingWeightFormat"].forEach((name) => {
    const field = fields[name];
    if (!field) return;
    [...field.options].forEach((option) => {
      const format = PRECISION_FORMATS[option.value];
      option.disabled = Boolean(format?.requiresBlackwell && !blackwell);
    });
    const current = PRECISION_FORMATS[field.value];
    if (current?.requiresBlackwell && !blackwell) field.value = name === "servingWeightFormat" ? "q4" : "fp8";
  });
}

function bytesToGb(bytes) {
  return bytes / 1024 ** 3;
}

function formatNumber(value, digits = 2) {
  if (!Number.isFinite(value)) return "0";
  return new Intl.NumberFormat("en-US", { maximumFractionDigits: digits }).format(value);
}

function formatBig(value, unit = "") {
  const abs = Math.abs(value);
  const units = [
    ["Y", 1e24],
    ["Z", 1e21],
    ["E", 1e18],
    ["P", 1e15],
    ["T", 1e12],
    ["B", 1e9],
    ["M", 1e6],
    ["K", 1e3],
  ];
  const found = units.find(([, size]) => abs >= size);
  if (!found) return `${formatNumber(value, 2)}${unit}`;
  return `${formatNumber(value / found[1], 2)} ${found[0]}${unit}`;
}

function formatBytesFromGb(gb) {
  if (gb >= 1024 ** 2) return `${formatNumber(gb / 1024 ** 2, 2)} EB`;
  if (gb >= 1024) return `${formatNumber(gb / 1024, 2)} TB`;
  return `${formatNumber(gb, 2)} GB`;
}

function formatDuration(seconds) {
  if (!Number.isFinite(seconds) || seconds <= 0) return "0 seconds";
  const days = seconds / 86400;
  if (days >= 365) return `${formatNumber(days / 365, 2)} years`;
  if (days >= 1) return `${formatNumber(days, 2)} days`;
  const hours = seconds / 3600;
  if (hours >= 1) return `${formatNumber(hours, 2)} hours`;
  return `${formatNumber(seconds / 60, 2)} minutes`;
}

function positiveInt(name) {
  return Math.max(1, Math.floor(numeric(name)));
}

function divisorProduct(...values) {
  return values.reduce((product, value) => product * Math.max(1, value), 1);
}

function getGpu() {
  if (choice("gpu") === "custom") {
    return { name: "Custom GPU", tflops: numeric("customTflops"), memoryGb: numeric("customMemory") };
  }
  return GPU_SPECS[choice("gpu")];
}

function attentionShape() {
  const numHeads = Math.max(1, numeric("numHeads"));
  const headDim = Math.max(1, numeric("headDim"));
  let numKvHeads = Math.max(1, numeric("numKvHeads"));
  if (choice("attentionType") === "mqa") numKvHeads = 1;
  if (choice("attentionType") === "mha") numKvHeads = numHeads;
  return { numHeads, numKvHeads: Math.min(numKvHeads, numHeads), headDim };
}

function clampRatio(value) {
  return Math.min(1, Math.max(0, value / 100));
}

function mixerProfile(kind, base) {
  const {
    dModel,
    seq,
    window,
    numHeads,
    numKvHeads,
    headDim,
    qDim,
    kvDim,
    useBias,
  } = base;
  const projectionParams = dModel * qDim + 2 * dModel * kvDim + qDim * dModel;
  const projectionBias = useBias ? qDim + 2 * kvDim + qDim : 0;
  const projectionFlops = 2 * dModel * (qDim + 2 * kvDim + qDim);
  const fullSpan = seq;
  const localSpan = Math.min(seq, window);
  const nsaSpan = Math.min(
    seq,
    localSpan + numeric("nsaSelectedBlocks") * numeric("nsaBlockSize") + numeric("nsaCompressedTokens"),
  );
  const stateDim = Math.max(1, numeric("stateDim"));
  const mambaExpansion = Math.max(1, numeric("mambaExpansion"));
  const convKernel = Math.max(1, numeric("convKernel"));
  const linearStateFlops = 4 * numHeads * headDim * stateDim;
  const linearCacheWidth = numHeads * headDim * stateDim;

  if (kind === "mamba2") {
    const inner = Math.round(mambaExpansion * dModel);
    const params = 3 * dModel * inner + inner * convKernel + 2 * inner * stateDim + projectionBias;
    const flops = 6 * dModel * inner + 2 * inner * convKernel + 4 * inner * stateDim;
    const cacheWidth = inner * (stateDim + convKernel);
    return {
      label: MIXER_LABELS[kind],
      params,
      flops,
      cacheWidth,
      cacheKind: "recurrent",
      span: 1,
      softmaxFlops: 0,
      projectionFlops: 6 * dModel * inner,
      extraFlops: 2 * inner * convKernel + 4 * inner * stateDim,
    };
  }

  let span = fullSpan;
  let extraParams = 0;
  let extraFlops = 0;
  let cacheWidth = choice("attentionType") === "mla" ? Math.max(1, numeric("mlaLatentDim")) : 2 * kvDim;
  let cacheKind = "sequence";

  if (kind === "sliding") span = localSpan;
  if (kind === "nsa") {
    span = nsaSpan;
    extraParams += dModel * numKvHeads;
    extraFlops += 2 * dModel * numKvHeads + 3 * numeric("nsaSelectedBlocks") * numeric("nsaBlockSize");
  }
  if (kind === "gated_attention") {
    extraParams += dModel * numHeads;
    extraFlops += 2 * dModel * numHeads + qDim;
  }
  if (kind === "linear" || kind === "gated_linear" || kind === "gated_delta") {
    span = 1;
    cacheWidth = linearCacheWidth;
    cacheKind = "recurrent";
    extraFlops += linearStateFlops;
    if (kind === "gated_linear") {
      extraParams += dModel * qDim;
      extraFlops += 2 * dModel * qDim + qDim;
    }
    if (kind === "gated_delta") {
      extraParams += 2 * dModel * qDim;
      extraFlops += 4 * dModel * qDim + 2 * qDim * stateDim;
    }
  }

  const attentionFlops = kind === "linear" || kind === "gated_linear" || kind === "gated_delta"
    ? 0
    : 4 * numHeads * span * headDim;
  const softmaxFlops = kind === "linear" || kind === "gated_linear" || kind === "gated_delta"
    ? 0
    : 3 * numHeads * span;

  return {
    label: MIXER_LABELS[kind],
    params: projectionParams + projectionBias + extraParams,
    flops: projectionFlops + attentionFlops + softmaxFlops + extraFlops,
    cacheWidth,
    cacheKind,
    span,
    softmaxFlops,
    projectionFlops,
    extraFlops,
    attentionFlops,
  };
}

function calculate() {
  const layers = numeric("layers");
  const dModel = numeric("dModel");
  const vocab = numeric("vocabSize");
  const seq = numeric("seqLen");
  const window = Math.min(seq, Math.max(1, numeric("attentionWindow")));
  const trainingMicroBatch = numeric("batchSize");
  const servingBatch = numeric("servingBatchSize");
  const trainTokens = numeric("trainTokens");
  const { numHeads, numKvHeads, headDim } = attentionShape();
  const qDim = numHeads * headDim;
  const kvDim = numKvHeads * headDim;
  const ffnHidden = Math.round(numeric("ffnMultiplier") * dModel);
  const expertHidden = Math.round(numeric("expertMultiplier") * dModel);
  const normScalars = choice("normType") === "layer" ? 2 : 1;
  const useBias = checked("bias");
  const mlpBiasPerLayer = useBias ? (choice("mlpType") === "gelu" ? ffnHidden + dModel : 2 * ffnHidden + dModel) : 0;
  const primaryRatio = clampRatio(numeric("primaryLayerRatio"));
  const secondaryRatio = 1 - primaryRatio;
  const primaryMixer = mixerProfile(choice("sequenceMixer"), { dModel, seq, window, numHeads, numKvHeads, headDim, qDim, kvDim, useBias });
  const secondaryMixer = mixerProfile(choice("secondaryMixer"), { dModel, seq, window, numHeads, numKvHeads, headDim, qDim, kvDim, useBias });
  const mixedMixer = {
    params: primaryRatio * primaryMixer.params + secondaryRatio * secondaryMixer.params,
    flops: primaryRatio * primaryMixer.flops + secondaryRatio * secondaryMixer.flops,
    sequenceCacheWidth:
      (primaryMixer.cacheKind === "sequence" ? primaryRatio * primaryMixer.cacheWidth : 0) +
      (secondaryMixer.cacheKind === "sequence" ? secondaryRatio * secondaryMixer.cacheWidth : 0),
    recurrentCacheWidth:
      (primaryMixer.cacheKind === "recurrent" ? primaryRatio * primaryMixer.cacheWidth : 0) +
      (secondaryMixer.cacheKind === "recurrent" ? secondaryRatio * secondaryMixer.cacheWidth : 0),
    span: primaryRatio * primaryMixer.span + secondaryRatio * secondaryMixer.span,
    projectionFlops: primaryRatio * primaryMixer.projectionFlops + secondaryRatio * secondaryMixer.projectionFlops,
    attentionFlops: primaryRatio * (primaryMixer.attentionFlops || 0) + secondaryRatio * (secondaryMixer.attentionFlops || 0),
    softmaxFlops: primaryRatio * primaryMixer.softmaxFlops + secondaryRatio * secondaryMixer.softmaxFlops,
    extraFlops: primaryRatio * primaryMixer.extraFlops + secondaryRatio * secondaryMixer.extraFlops,
  };

  const embeddingParams = vocab * dModel;
  const normParamsPerLayer = 2 * normScalars * dModel + (checked("qkNorm") ? 2 * normScalars * headDim * numHeads : 0);
  const attentionParams = mixedMixer.params;

  let mlpParams = 0;
  let activeMlpParams = 0;
  let routerParams = 0;
  let mlpFlopsPerToken = 0;
  if (choice("mlpType") === "gelu") {
    mlpParams = 2 * dModel * ffnHidden + mlpBiasPerLayer;
    activeMlpParams = mlpParams;
    mlpFlopsPerToken = 4 * dModel * ffnHidden + 8 * ffnHidden;
  } else if (choice("mlpType") === "moe") {
    const experts = Math.max(1, numeric("numExperts"));
    const activeExperts = Math.min(experts, Math.max(1, numeric("activeExperts")));
    routerParams = experts * dModel;
    mlpParams = experts * 3 * dModel * expertHidden + routerParams + mlpBiasPerLayer;
    activeMlpParams = activeExperts * 3 * dModel * expertHidden + routerParams + mlpBiasPerLayer;
    mlpFlopsPerToken = activeExperts * (6 * dModel * expertHidden + 6 * expertHidden) + 2 * experts * dModel + 3 * experts;
  } else {
    mlpParams = 3 * dModel * ffnHidden + mlpBiasPerLayer;
    activeMlpParams = mlpParams;
    mlpFlopsPerToken = 6 * dModel * ffnHidden + 6 * ffnHidden;
  }

  const finalNormParams = normScalars * dModel;
  const logitsParams = checked("tieEmbeddings") ? 0 : embeddingParams;
  const totalParams = embeddingParams + layers * (attentionParams + mlpParams + normParamsPerLayer) + finalNormParams + logitsParams;
  const activeParams = embeddingParams + layers * (attentionParams + activeMlpParams + normParamsPerLayer) + finalNormParams + logitsParams;

  const projectionFlopsPerToken = mixedMixer.projectionFlops;
  const attentionMatmulFlopsPerToken = mixedMixer.attentionFlops;
  const softmaxFlopsPerToken = mixedMixer.softmaxFlops;
  const ropeFlopsPerToken = checked("rope") ? 0.75 * qDim : 0;
  const qkNormFlopsPerToken = checked("qkNorm") ? 8 * qDim : 0;
  const normFlopsPerToken = (choice("normType") === "layer" ? 14 : 8) * dModel;
  const logitsFlopsPerToken = checked("includeLogits") ? 2 * dModel * vocab : 0;
  const perLayerFlopsPerToken = mixedMixer.flops + ropeFlopsPerToken + qkNormFlopsPerToken + normFlopsPerToken + mlpFlopsPerToken;
  const forwardFlopsPerToken = 2 * vocab * dModel + layers * perLayerFlopsPerToken + normFlopsPerToken + logitsFlopsPerToken;
  const forwardBatchFlops = forwardFlopsPerToken * trainingMicroBatch * seq;
  const trainingFlops = 3 * forwardFlopsPerToken * trainTokens;

  const trainingWeightFormat = precisionFormat("weightFormat");
  const servingWeightFormat = precisionFormat("servingWeightFormat");
  const weightGb = bytesToGb(totalParams * trainingWeightFormat.bytes);
  const inferenceWeightGb = bytesToGb(totalParams * servingWeightFormat.bytes);
  const activeWeightGb = bytesToGb(activeParams * trainingWeightFormat.bytes);
  const activeInferenceWeightGb = bytesToGb(activeParams * servingWeightFormat.bytes);
  const gradientGb = bytesToGb(totalParams * 2);
  const optimizerMultiplier = choice("optimizer") === "adamw" ? 8 : choice("optimizer") === "sgd" ? 2 : 0;
  const optimizerGb = bytesToGb(totalParams * optimizerMultiplier);
  const kvCacheTokens = seq * mixedMixer.sequenceCacheWidth + mixedMixer.recurrentCacheWidth;
  const kvCacheGb = bytesToGb(servingBatch * layers * kvCacheTokens * numeric("kvBytes"));
  const activationFactor = checked("checkpointing") ? 6 : 18;
  const activationGb = bytesToGb(trainingMicroBatch * seq * layers * dModel * 2 * activationFactor);
  const inferenceMemoryGb = inferenceWeightGb + kvCacheGb;
  const trainingMemoryGb = weightGb + gradientGb + optimizerGb + activationGb;

  const gpu = getGpu();
  const gpuCount = numeric("gpuCount");
  const effectiveFlops = gpu.tflops * 1e12 * gpuCount * (numeric("mfu") / 100);
  const trainingSeconds = trainingFlops / effectiveFlops;
  const inferenceGpus = Math.ceil(inferenceMemoryGb / gpu.memoryGb);
  const trainingGpus = Math.ceil(trainingMemoryGb / gpu.memoryGb);
  const distributed = calculateDistributedTraining({
    layers,
    seq,
    trainingMicroBatch,
    servingBatch,
    totalParams,
    activeParams,
    weightGb,
    activeWeightGb,
    gradientGb,
    optimizerGb,
    activationGb,
    gpu,
    gpuCount,
  });

  return {
    layers,
    dModel,
    seq,
    batch: trainingMicroBatch,
    trainingMicroBatch,
    servingBatch,
    window,
    primaryRatio,
    primaryMixer,
    secondaryMixer,
    mixedMixer,
    kvCacheTokens,
    vocab,
    numHeads,
    numKvHeads,
    headDim,
    qDim,
    kvDim,
    ffnHidden,
    expertHidden,
    totalParams,
    activeParams,
    embeddingParams,
    attentionParams,
    mlpParams,
    activeMlpParams,
    routerParams,
    forwardFlopsPerToken,
    forwardBatchFlops,
    trainingFlops,
    perLayer: {
      "QKV + output": projectionFlopsPerToken,
      "Mixer core": attentionMatmulFlopsPerToken + softmaxFlopsPerToken + mixedMixer.extraFlops,
      "MLP": mlpFlopsPerToken,
      "Norm + position": ropeFlopsPerToken + qkNormFlopsPerToken + normFlopsPerToken,
    },
    memory: {
      Weights: weightGb,
      "Serving weights": inferenceWeightGb,
      "KV cache": kvCacheGb,
      Gradients: gradientGb,
      Optimizer: optimizerGb,
      Activations: activationGb,
    },
    activeWeightGb,
    activeInferenceWeightGb,
    trainingWeightFormat,
    servingWeightFormat,
    inferenceWeightGb,
    inferenceMemoryGb,
    trainingMemoryGb,
    gpu,
    gpuCount,
    trainingSeconds,
    inferenceGpus,
    trainingGpus,
    distributed,
  };
}

function calculateDistributedTraining(base) {
  const dp = positiveInt("dpSize");
  const tp = positiveInt("tpSize");
  const pp = positiveInt("ppSize");
  const cp = positiveInt("cpSize");
  const ep = positiveInt("epSize");
  const gradAccum = positiveInt("gradAccumSteps");
  const configuredGpus = divisorProduct(dp, tp, pp, cp, ep);
  const gpuMismatch = configuredGpus !== base.gpuCount;
  const zeroStage = choice("zeroStage");
  const recomputeMode = choice("recomputeMode");
  const paramPersistence = clampRatio(numeric("paramPersistencePct"));
  const gradBucketGb = numeric("gradBucketGb");
  const allGatherBucketGb = numeric("allGatherBucketGb");
  const workspaceGb = numeric("workspaceGb");
  const reserveRatio = clampRatio(numeric("cudaReservePct"));
  const fragmentationRatio = clampRatio(numeric("fragmentationPct"));
  const activeFraction = base.totalParams > 0 ? Math.min(1, base.activeParams / base.totalParams) : 1;

  const perRankModelShard = divisorProduct(tp, pp);
  const expertShard = Math.max(1, ep);
  const denseWeightGb = base.weightGb * activeFraction;
  const expertExtraWeightGb = Math.max(0, base.weightGb - denseWeightGb);
  const denseGradientGb = base.gradientGb * activeFraction;
  const expertExtraGradientGb = Math.max(0, base.gradientGb - denseGradientGb);
  const denseOptimizerGb = base.optimizerGb * activeFraction;
  const expertExtraOptimizerGb = Math.max(0, base.optimizerGb - denseOptimizerGb);

  const modelWeightGb = (denseWeightGb + expertExtraWeightGb / expertShard) / perRankModelShard;
  const modelGradientGb = (denseGradientGb + expertExtraGradientGb / expertShard) / perRankModelShard;
  const modelOptimizerGb = (denseOptimizerGb + expertExtraOptimizerGb / expertShard) / perRankModelShard;
  const dpShard = Math.max(1, dp);

  let paramGb = modelWeightGb;
  let gradGb = modelGradientGb;
  let optimizerGb = checked("offloadOptimizer") ? 0 : modelOptimizerGb;
  let allGatherPeakGb = 0;
  let reduceBucketPeakGb = 0;

  if (zeroStage === "zero1") {
    optimizerGb /= dpShard;
  } else if (zeroStage === "zero2") {
    optimizerGb /= dpShard;
    gradGb /= dpShard;
    reduceBucketPeakGb = gradBucketGb;
  } else if (zeroStage === "zero3" || zeroStage === "fsdp") {
    paramGb = checked("offloadParams") ? modelWeightGb * paramPersistence : modelWeightGb / dpShard + modelWeightGb * paramPersistence;
    gradGb /= dpShard;
    optimizerGb /= dpShard;
    allGatherPeakGb = Math.min(modelWeightGb, allGatherBucketGb + modelWeightGb * 0.02);
    reduceBucketPeakGb = gradBucketGb;
  }

  if (checked("offloadParams") && (zeroStage === "ddp" || zeroStage === "zero1" || zeroStage === "zero2")) {
    paramGb = modelWeightGb * Math.max(0.02, paramPersistence);
    allGatherPeakGb = Math.max(allGatherPeakGb, allGatherBucketGb);
  }

  const recomputeFactor = {
    none: 1,
    selective: 0.45,
    full: 0.25,
    aggressive: 0.14,
  }[recomputeMode] || 1;
  const legacyCheckpointFactor = checked("checkpointing") ? 0.75 : 1;
  const activationPartitionFactor = checked("activationPartitioning") ? tp : 1;
  const sequenceParallelFactor = checked("sequenceParallel") ? Math.sqrt(tp) : 1;
  const sequenceFactor = cp;
  const flashFactor = checked("flashAttention") ? 0.72 : 1;
  const ppFactor = Math.max(1, pp);
  const activationParallelFactor = activationPartitionFactor * sequenceParallelFactor;
  const activationGb = base.activationGb * recomputeFactor * legacyCheckpointFactor * flashFactor / divisorProduct(activationParallelFactor, sequenceFactor, ppFactor);
  const activationPeakGb = activationGb * (1 + Math.min(0.25, 1 / gradAccum));
  const activationSavedGb = base.activationGb - activationGb;

  const staticModelGb = paramGb + gradGb + optimizerGb;
  const communicationGb = allGatherPeakGb + reduceBucketPeakGb;
  const frameworkGb = workspaceGb;
  const beforeOverheadGb = staticModelGb + activationPeakGb + communicationGb + frameworkGb;
  const overheadGb = beforeOverheadGb * (reserveRatio + fragmentationRatio);
  const peakGb = beforeOverheadGb + overheadGb;
  const memoryUtilization = base.gpu.memoryGb > 0 ? peakGb / base.gpu.memoryGb : 0;

  return {
    dp,
    tp,
    pp,
    cp,
    ep,
    gradAccum,
    configuredGpus,
    gpuMismatch,
    zeroStage,
    recomputeMode,
    perGpu: {
      Params: paramGb,
      Gradients: gradGb,
      Optimizer: optimizerGb,
      Activations: activationPeakGb,
      "Comm buckets": communicationGb,
      "CUDA/PyTorch": frameworkGb + overheadGb,
    },
    timeline: {
      "After model load": paramGb + frameworkGb,
      "Forward peak": paramGb + activationPeakGb + allGatherPeakGb + frameworkGb,
      "Backward peak": paramGb + activationPeakGb + gradGb + allGatherPeakGb + reduceBucketPeakGb + frameworkGb,
      "Optimizer step": paramGb + gradGb + optimizerGb + reduceBucketPeakGb + frameworkGb,
      "Reserved peak": peakGb,
    },
    staticModelGb,
    activationPeakGb,
    activationSavedGb,
    communicationGb,
    activationParallelFactor,
    overheadGb,
    peakGb,
    fits: peakGb <= base.gpu.memoryGb,
    memoryUtilization,
  };
}

function renderBars(target, entries, formatter) {
  const max = Math.max(...entries.map(([, value]) => value), 1);
  target.innerHTML = entries
    .map(([label, value]) => {
      const width = Math.max(1, (value / max) * 100);
      return `<div class="bar-row">
        <div class="bar-label">${label}</div>
        <div class="bar-track"><div class="bar-fill" style="width:${width}%"></div></div>
        <div class="bar-value">${formatter(value)}</div>
      </div>`;
    })
    .join("");
}

function render() {
  normalizeMixerSelection();
  updateMechanismControls();
  updateMlpControls();
  updatePrecisionControls();
  const result = calculate();
  const kvRatio = result.numHeads / result.numKvHeads;
  const activeMixers = selectedActiveMixers();
  const hasKvPath = usesAny(activeMixers, NON_MAMBA_MIXERS);
  document.querySelector("#param-pill").textContent = `${formatBig(result.totalParams)} params`;
  document.querySelector("#kv-ratio").textContent = hasKvPath
    ? `${MIXER_LABELS[activeMixers[0]]}, KV ${formatNumber(kvRatio, 1)}:1`
    : MIXER_LABELS[activeMixers[0]];
  document.querySelector("#active-param-note").textContent = `${formatBig(result.activeParams)} active params`;
  document.querySelector("#hardware-note").textContent = `${result.gpu.name}, ${formatNumber(result.gpu.tflops, 0)} TFLOP/s`;
  document.querySelector("#precision-note").textContent = isBlackwellGpu()
    ? "Blackwell-only MXFP8 and NVFP4 formats are available."
    : "MXFP8 and NVFP4 require a Blackwell GPU such as B200.";
  const mismatch = result.distributed.gpuMismatch;
  document.querySelector("#parallel-note").textContent = mismatch
    ? `${formatNumber(result.distributed.configuredGpus, 0)} configured vs ${formatNumber(result.gpuCount, 0)} available`
    : `${formatNumber(result.distributed.configuredGpus, 0)} configured GPUs`;
  const warning = document.querySelector("#parallel-warning");
  const nonDp = divisorProduct(result.distributed.tp, result.distributed.pp, result.distributed.cp, result.distributed.ep);
  const canFitDp = result.gpuCount % nonDp === 0;
  warning.className = `notice ${mismatch ? "is-warning" : "is-ok"}`;
  warning.textContent = mismatch
    ? `Parallelism asks for ${formatNumber(result.distributed.configuredGpus, 0)} GPUs, but hardware GPU count is ${formatNumber(result.gpuCount, 0)}. Sync GPUs updates hardware count; Fit DP ${canFitDp ? "can change data parallelism to match available GPUs" : `cannot match exactly because ${formatNumber(result.gpuCount, 0)} is not divisible by TP x PP x CP x EP = ${formatNumber(nonDp, 0)}`}.`
    : `Parallelism product matches the available GPU count.`;

  document.querySelector("#training-flops").textContent = `${formatBig(result.trainingFlops, "FLOPs")}`;
  document.querySelector("#training-time").textContent = `${formatDuration(result.trainingSeconds)} on ${formatNumber(result.gpuCount, 0)} GPUs`;
  document.querySelector("#forward-token").textContent = `${formatBig(result.forwardFlopsPerToken, "FLOPs")}`;
  document.querySelector("#batch-forward").textContent = `${formatBig(result.forwardBatchFlops, "FLOPs")} per training microbatch`;
  document.querySelector("#inference-memory").textContent = formatBytesFromGb(result.inferenceMemoryGb);
  document.querySelector("#gpu-fit").textContent = `${formatNumber(result.inferenceGpus, 0)} ${result.gpu.name} GPUs for weights + KV`;
  document.querySelector("#training-memory").textContent = formatBytesFromGb(result.distributed.peakGb);
  document.querySelector("#training-gpu-fit").textContent = `${result.distributed.fits ? "fits" : "does not fit"} on ${result.gpu.memoryGb} GB ${result.gpu.name}`;

  document.querySelector("#total-memory-label").textContent = `${formatNumber(result.distributed.memoryUtilization * 100, 0)}% of GPU memory`;
  renderBars(
    document.querySelector("#memory-bars"),
    Object.entries(result.distributed.perGpu),
    (value) => formatBytesFromGb(value),
  );

  document.querySelector("#timeline-label").textContent = `${formatBytesFromGb(result.distributed.peakGb)} peak`;
  renderBars(
    document.querySelector("#timeline-bars"),
    Object.entries(result.distributed.timeline),
    (value) => formatBytesFromGb(value),
  );

  document.querySelector("#flops-label").textContent = "per token, weighted layer mix";
  renderBars(
    document.querySelector("#flops-bars"),
    Object.entries(result.perLayer),
    (value) => formatBig(value, "FLOPs"),
  );

  const ledger = [
    ["Stored parameters", formatBig(result.totalParams)],
    ["Active parameters / token", formatBig(result.activeParams)],
    ["Embeddings", formatBig(result.embeddingParams)],
    ["Attention params / layer", formatBig(result.attentionParams)],
    ["MLP params / layer", formatBig(result.mlpParams)],
    ["Active MLP params / layer", formatBig(result.activeMlpParams)],
    ["Primary mixer", `${result.primaryMixer.label} (${formatNumber(result.primaryRatio * 100, 0)}% layers)`],
    ["Secondary mixer", `${result.secondaryMixer.label} (${formatNumber((1 - result.primaryRatio) * 100, 0)}% layers)`],
    ["Attention heads", `${result.numHeads} Q, ${result.numKvHeads} KV, ${result.headDim} dim`],
    ["Average mixer span", `${formatNumber(result.mixedMixer.span, 0)} of ${formatNumber(result.seq, 0)} tokens`],
    ["Training weight format", result.trainingWeightFormat.label],
    ["Training weight memory", formatBytesFromGb(result.memory.Weights)],
    ["Active training weights", formatBytesFromGb(result.activeWeightGb)],
    ["Serving weight format", result.servingWeightFormat.label],
    ["Serving weight memory", formatBytesFromGb(result.memory["Serving weights"])],
    ["Active serving weights", formatBytesFromGb(result.activeInferenceWeightGb)],
    ["Serving batch", formatNumber(result.servingBatch, 0)],
    ["KV cache memory", formatBytesFromGb(result.memory["KV cache"])],
    ["Training microbatch compute", formatBig(result.forwardBatchFlops, "FLOPs")],
  ];

  document.querySelector("#ledger").innerHTML = ledger
    .map(([name, value]) => `<tr><td>${name}</td><td>${value}</td></tr>`)
    .join("");

  const parallelLedger = [
    ["Parallel shape", `DP ${result.distributed.dp} x TP ${result.distributed.tp} x PP ${result.distributed.pp} x CP ${result.distributed.cp} x EP ${result.distributed.ep}`],
    ["Configured GPUs", formatNumber(result.distributed.configuredGpus, 0)],
    ["Available GPUs input", formatNumber(result.gpuCount, 0)],
    ["ZeRO / FSDP mode", choice("zeroStage").toUpperCase()],
    ["Gradient accumulation", `${result.distributed.gradAccum} steps`],
    ["Recompute policy", choice("recomputeMode")],
    ["Activation parallel divisor", formatNumber(result.distributed.activationParallelFactor, 2)],
    ["Param memory / GPU", formatBytesFromGb(result.distributed.perGpu.Params)],
    ["Gradient memory / GPU", formatBytesFromGb(result.distributed.perGpu.Gradients)],
    ["Optimizer memory / GPU", formatBytesFromGb(result.distributed.perGpu.Optimizer)],
    ["Activation peak / GPU", formatBytesFromGb(result.distributed.activationPeakGb)],
    ["Activation saved", formatBytesFromGb(Math.max(0, result.distributed.activationSavedGb))],
    ["Comm buckets / GPU", formatBytesFromGb(result.distributed.communicationGb)],
    ["Reserved + fragmented", formatBytesFromGb(result.distributed.overheadGb)],
    ["Peak / GPU", formatBytesFromGb(result.distributed.peakGb)],
  ];

  document.querySelector("#fit-pill").textContent = `${formatNumber(result.distributed.memoryUtilization * 100, 0)}% used`;
  document.querySelector("#parallel-ledger").innerHTML = parallelLedger
    .map(([name, value]) => `<tr><td>${name}</td><td>${value}</td></tr>`)
    .join("");
}

function applyPreset(name) {
  const preset = PRESETS[name];
  Object.entries(preset).forEach(([key, value]) => {
    const field = fields[key];
    if (!field) return;
    if (field.type === "checkbox") field.checked = Boolean(value);
    else field.value = value;
  });
  render();
}

function summaryText() {
  const result = calculate();
  return [
    `LLM sizing summary`,
    `Stored params: ${formatBig(result.totalParams)}`,
    `Active params/token: ${formatBig(result.activeParams)}`,
    `Training compute: ${formatBig(result.trainingFlops, "FLOPs")}`,
    `Estimated training time: ${formatDuration(result.trainingSeconds)} on ${formatNumber(result.gpuCount, 0)} ${result.gpu.name} GPUs`,
    `Forward FLOPs/token: ${formatBig(result.forwardFlopsPerToken, "FLOPs")}`,
    `Training microbatch: ${formatNumber(result.trainingMicroBatch, 0)}`,
    `Serving batch: ${formatNumber(result.servingBatch, 0)}`,
    `Training weight format: ${result.trainingWeightFormat.label}`,
    `Serving weight format: ${result.servingWeightFormat.label}`,
    `Inference memory: ${formatBytesFromGb(result.inferenceMemoryGb)}`,
    `Static training memory: ${formatBytesFromGb(result.trainingMemoryGb)}`,
    `Peak per-GPU training memory: ${formatBytesFromGb(result.distributed.peakGb)}`,
    `Parallel shape: DP ${result.distributed.dp} x TP ${result.distributed.tp} x PP ${result.distributed.pp} x CP ${result.distributed.cp} x EP ${result.distributed.ep}`,
    `ZeRO/FSDP: ${choice("zeroStage")}`,
    `Mixer: ${result.primaryMixer.label} ${formatNumber(result.primaryRatio * 100, 0)}% / ${result.secondaryMixer.label} ${formatNumber((1 - result.primaryRatio) * 100, 0)}%`,
    `KV style: ${choice("attentionType").toUpperCase()} with ${result.numHeads} Q heads and ${result.numKvHeads} KV heads`,
    `MLP: ${choice("mlpType")}`,
  ].join("\n");
}

form.addEventListener("input", render);
form.addEventListener("change", render);
document.querySelector("#load-llama").addEventListener("click", () => applyPreset("llama"));
document.querySelector("#load-moe").addEventListener("click", () => applyPreset("moe"));
document.querySelector("#load-small").addEventListener("click", () => applyPreset("small"));
themeToggle.addEventListener("click", () => {
  applyTheme(document.documentElement.dataset.theme === "dark" ? "light" : "dark");
});
document.querySelector("#copy-summary").addEventListener("click", async () => {
  await navigator.clipboard.writeText(summaryText());
});
document.querySelector("#sync-gpus").addEventListener("click", () => {
  const configured = calculate().distributed.configuredGpus;
  fields.gpuCount.value = configured;
  render();
});
document.querySelector("#fit-dp").addEventListener("click", () => {
  const nonDp = divisorProduct(
    positiveInt("tpSize"),
    positiveInt("ppSize"),
    positiveInt("cpSize"),
    positiveInt("epSize"),
  );
  const available = positiveInt("gpuCount");
  fields.dpSize.value = available % nonDp === 0
    ? Math.max(1, available / nonDp)
    : Math.max(1, Math.floor(available / nonDp));
  render();
});

render();
