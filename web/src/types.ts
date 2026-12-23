export type Predictor = "edge_directed" | "bilinear" | "med" | "rcan_style" | "two_pass" | "rcan" | "rcan2" | "auto";
export type Coding = "single" | "areas";
export type SelectedPredictor = "edge_directed" | "bilinear" | "med" | "rcan_style" | "rcan";

export type PredictorTrial = {
  method: SelectedPredictor;
  bit_length: number;
  mean_abs_residual: number;
  order: number;
};


export type QualityMetrics = {
  psnr: number | string;
  ssim: number;
  mse: number;
  mae: number;
};

export type AttackResult = {
  attack: string;
  domain: string;
  detected: boolean;
  validIndexes: number[];
  usedIndexes: number[];
  recovery: string;
  exact: boolean;
  message: string;
};

export type LeakageBin = {
  byte: number;
  share: number;
};

export type Leakage = {
  heldIndexes: number[];
  witnessShare: number;
  pairsExamined: number;
  candidatesPerPair: number;
  distinctSecretsPerPair: number;
  entropyBits: number;
  maxCandidateProbability: number;
  candidatesAfterExtraShare: number;
  guessMae: number;
  flatGrayMae: number;
  histogram: LeakageBin[];
  verdict: string;
};

export type RuntimeRow = {
  size: number;
  pixels: number;
  encode_ms: number;
  stage3_ms: number;
};

export type RuntimeReport = {
  current: {
    pixels: number;
    method: string;
    runs: number;
    ownerPhasesMs: Record<string, number>;
    encodeMs: number;
    encodeMsStd: number;
    stagesMs: Record<string, { mean: number; std: number }>;
    receiverTotalMs: number;
  };
  scaling: {
    rows: RuntimeRow[];
    encodeExponent: number;
    recoverExponent: number;
    modelExponents: Record<string, number>;
    encryptionModels: Record<string, number>;
    decryptionModels: Record<string, number>;
  };
  paperClaim: { encryption: string; decryption: string };
  verdict: string;
};

export type CapacityPoint = {
  protectedPercent: number;
  protectedPixels: number;
  fits: boolean;
  bppFree: number | null;
  bppPaper: number | null;
  msaCostBpp: number | null;
  codeCostBpp: number | null;
  exact: boolean | null;
  error: string | null;
};

export type CapacityReport = {
  pixels: number;
  method: string;
  ceilingBpp: number;
  claimBpp: number;
  rows: CapacityPoint[];
  operatingPoint: number | null;
  verdict: string;
};

export type RobustnessRow = {
  damaged: number;
  subsets: number;
  exact: number;
  refused: number;
  inScope: number;
  missed: number;
  outOfScope: number;
  cleanRejected: number;
  minValid: number;
  maxValid: number;
};

export type RobustnessReport = {
  threshold: number;
  shares: number;
  rows: RobustnessRow[];
  tag: {
    bits: number;
    guessTrials: number;
    guessAccepts: number;
    blindGuessSuccess: number;
    birthdayAttempts: number;
    replayRejected: boolean;
  };
  verdict: string;
};

export type BatchRow = {
  image: string;
  msaNote: string;
  msaTop: number;
  msaLeft: number;
  msaHeight: number;
  msaWidth: number;
  msaPercent: number;
  predictorSelected: string;
  bppPaper: number;
  bppFree: number;
  abovePaperClaim: boolean;
  quotedBpp: number | null;
  bppDelta: number | null;
  shareEntropy: number;
  horizontalCorrelation: number;
  verticalCorrelation: number;
  npcr: number;
  uaci: number;
  maskedPsnr: number | null;
  maskedSsim: number;
  stage1Exact: boolean;
  stage2Exact: boolean;
  stage3Exact: boolean;
  tamperedShareDetected: boolean;
  tamperedRecoveryExact: boolean;
  encodeMs: number;
};

export type BatchReport = {
  predictor: string;
  ceilingBpp: number;
  claimBpp: number;
  rows: BatchRow[];
  summary: {
    images: number;
    stage3Exact: number;
    allExact: boolean;
    resilientRecoveries: number;
    tamperedSharesDetected: number;
    meanBppPaper: number;
    meanQuotedBpp: number | null;
    meanBppDelta: number | null;
    meanAbsBppDelta: number | null;
    imagesAboveClaim: number;
    meanNpcr: number;
    idealNpcr: number;
    meanUaci: number;
    idealUaci: number;
    meanShareEntropy: number;
    meanAbsCorrelation: number;
    shareMinValue: number;
    shareMaxValue: number;
    meanMaskedPsnr: number | null;
    meanMaskedSsim: number;
    meanEncodeMs: number;
  };
  comparison: {
    rates: { scheme: string; bpp: number; source: string; ours: boolean }[];
    features: { property: string; published: string; ours: string; evidence: string; measured: string }[];
    paperAverageBpp: number;
    measuredAverageBpp: number;
    averageGapBpp: number;
    bestCompetitorBpp: number;
    verdict: string;
  };
  verdict: string;
};

export type WorkedExamples = {
  checks: { example: string; quantity: string; paperPrints: string; thisImplementation: string; kind: string; match: boolean; note: string }[];
  summary: {
    checks: number;
    exact: number;
    paperSlips: number;
    conventions: number;
    mismatching: number;
    figure5SharesMatch: boolean;
    figure5ColumnMismatches: number;
    figure6SequenceMatches: boolean;
    figure6GridsMatch: boolean;
    figure6ByteStringMatches: boolean;
    figure6VariantMatches: boolean;
    fieldPolynomial: string;
  };
  figure5: {
    blocks: { block: number; pair: number[]; coefficient: number; key: number; equationShares: number[]; computedShares: number[]; sharesMatch: boolean; subsetsRecovered: string }[];
    printedStackColumn: number[][];
    computedStackColumn: number[][];
  };
  figure6: {
    masked: number[][];
    predicted: number[][];
    lowResolution: number[][];
    printedSequence: number[];
    computedSequence: number[];
    blockMajorSequence: number[];
    printedTokens: string[];
    bitLength: number;
    ourStreamBits: number;
    printedBytes: number[];
    computedBytes: number[];
    variantBytes: number[];
    encryptedShare: number[][];
    finalShare: number[][];
    embeddedShare: number[][];
    capacitySlots: number;
    usedSlots: number;
    maskedRebuiltExact: boolean;
  };
  verdict: string;
};

export type Rect = {
  top: number;
  left: number;
  height: number;
  width: number;
};

export type Share = {
  index: number;
  label: string;
  image: string;
  valid: boolean;
};

export type MetricRow = {
  share: number;
  entropy: number;
  horizontalCorrelation: number;
  verticalCorrelation: number;
  npcr: number;
  uaci: number;
};

export type Threshold = {
  r: number;
  n: number;
};

export type Job = {
  jobId: string;
  threshold: Threshold;
  predictor: SelectedPredictor;
  requestedPredictor: Predictor;
  predictorSelection: "manual" | "automatic";
  predictorCandidates: PredictorTrial[];
  original: string;
  masked: string;
  quality: {
    masked: { whole: QualityMetrics; msa: QualityMetrics | null };
    stage3: QualityMetrics;
  };
  lr: string;
  shares: Share[];
  stats: Record<string, unknown>;
  msaMode: "manual" | "auto_texture" | "auto_edge" | "auto_saliency";
  inpaintingMethod?: "telea" | "contextual" | "lama";
  coding?: Coding;
  msaRect: Rect | null;
  metrics: MetricRow[];
};

export type Recovery = {
  stage: number;
  title: string;
  image: string;
  exact: boolean;
  width: number;
  height: number;
  validIndexes?: number[];
  usedIndexes?: number[];
  withheldIndexes?: number[];
};
