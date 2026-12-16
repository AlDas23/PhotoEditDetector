from dataclasses import dataclass, field
import cv2
import numpy as np
import matplotlib.pyplot as plt


@dataclass
class HistogramResult:
    emptyBinRatio: dict = field(default_factory=dict)
    roughness: dict = field(default_factory=dict)
    combScore: dict = field(default_factory=dict)
    clipping: dict = field(default_factory=dict)
    blockMap: np.ndarray | None = None
    blockMask: np.ndarray | None = None
    score: float = 0.0
    verdict: str = ""


class HistogramDetector:
    CHANNEL_NAMES = ("B", "G", "R")

    def __init__(self, imageBgr: np.ndarray, blockSize: int = 64):
        if imageBgr.dtype != np.uint8:
            raise ValueError("Expected 8-bit image")
        if imageBgr.ndim == 2:
            imageBgr = cv2.cvtColor(imageBgr, cv2.COLOR_GRAY2BGR)
        self.image = imageBgr
        self.gray = cv2.cvtColor(imageBgr, cv2.COLOR_BGR2GRAY)
        self.blockSize = blockSize

    @staticmethod
    def ComputeHistogram(channel: np.ndarray) -> np.ndarray:
        return np.bincount(channel.ravel(), minlength=256).astype(np.float64)

    def ChannelHistograms(self) -> dict:
        return {
            name: self.ComputeHistogram(self.image[:, :, i])
            for i, name in enumerate(self.CHANNEL_NAMES)
        }

    @staticmethod
    def ActiveRange(hist: np.ndarray, tail: float = 0.005) -> tuple[int, int]:
        cdf = np.cumsum(hist) / hist.sum()
        lo = int(np.searchsorted(cdf, tail))
        hi = int(np.searchsorted(cdf, 1 - tail))
        return lo, max(hi, lo + 1)

    def EmptyBinRatio(self, hist: np.ndarray) -> float:
        lo, hi = self.ActiveRange(hist)
        segment = hist[lo : hi + 1]
        return float(np.mean(segment == 0))

    def Roughness(self, hist: np.ndarray) -> float:
        lo, hi = self.ActiveRange(hist)
        h = hist[lo : hi + 1]
        if len(h) < 8:
            return 0.0
        neighbours = (h[:-2] + h[2:]) / 2
        return float(np.mean(np.abs(h[1:-1] - neighbours)) / (h.mean() + 1e-9))

    def CombScore(self, hist: np.ndarray) -> float:
        lo, hi = self.ActiveRange(hist)
        h = hist[lo : hi + 1]
        if len(h) < 16:
            return 0.0
        h = h - cv2.GaussianBlur(h.reshape(-1, 1), (0, 0), 3).ravel()
        spectrum = np.abs(np.fft.rfft(h * np.hanning(len(h))))[2:]
        return float(spectrum.max() / (spectrum.mean() + 1e-9))

    @staticmethod
    def Clipping(hist: np.ndarray, width: int = 2) -> tuple[float, float]:
        total = hist.sum()
        return float(hist[:width].sum() / total), float(hist[-width:].sum() / total)

    def BlockInconsistencyMap(self) -> np.ndarray:
        g = self.gray
        bs = self.blockSize
        globalH = cv2.calcHist([g], [0], None, [64], [0, 256])
        cv2.normalize(globalH, globalH, 1, 0, cv2.NORM_L1)

        rows, cols = g.shape[0] // bs, g.shape[1] // bs
        dist = np.zeros((rows, cols), np.float32)
        for r in range(rows):
            for c in range(cols):
                block = g[r * bs : (r + 1) * bs, c * bs : (c + 1) * bs]
                bh = cv2.calcHist([block], [0], None, [64], [0, 256])
                cv2.normalize(bh, bh, 1, 0, cv2.NORM_L1)
                dist[r, c] = cv2.compareHist(globalH, bh, cv2.HISTCMP_BHATTACHARYYA)
        return (dist - dist.mean()) / (dist.std() + 1e-9)

    @staticmethod
    def BinarizeMap(zmap: np.ndarray) -> np.ndarray:
        m = cv2.normalize(zmap, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
        _, mask = cv2.threshold(m, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        return cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))

    def Analyze(self) -> HistogramResult:
        res = HistogramResult()
        for name, hist in self.ChannelHistograms().items():
            res.emptyBinRatio[name] = self.EmptyBinRatio(hist)
            res.roughness[name] = self.Roughness(hist)
            res.combScore[name] = self.CombScore(hist)
            res.clipping[name] = self.Clipping(hist)

        res.blockMap = self.BlockInconsistencyMap()
        res.blockMask = self.BinarizeMap(res.blockMap)

        gaps = np.mean(list(res.emptyBinRatio.values()))
        comb = np.mean(list(res.combScore.values()))
        rough = np.mean(list(res.roughness.values()))
        s = (
            0.4 * min(gaps / 0.3, 1.0)
            + 0.4 * min(max(comb - 4, 0) / 6, 1.0)
            + 0.2 * min(rough / 1.0, 1.0)
        )
        res.score = float(s)
        res.verdict = (
            "Likely edited"
            if s > 0.6
            else "Suspicious" if s > 0.3 else "No histogram traces found"
        )
        return res

    def Plot(self, result: HistogramResult | None = None):
        result = result or self.Analyze()
        fig, ax = plt.subplots(1, 3, figsize=(15, 4))
        colors = {"B": "b", "G": "g", "R": "r"}
        for name, hist in self.ChannelHistograms().items():
            ax[0].plot(hist, color=colors[name], label=name, lw=0.8)
        ax[0].set_title(f"Histograms  (score={result.score:.2f}: {result.verdict})")
        ax[0].legend()

        im = ax[1].imshow(result.blockMap, cmap="hot")
        ax[1].set_title("Block inconsistency (z-score)")
        fig.colorbar(im, ax=ax[1])

        ax[2].imshow(result.blockMask, cmap="gray")
        ax[2].set_title("Binarized suspicious blocks")
        plt.tight_layout()
        plt.show()
