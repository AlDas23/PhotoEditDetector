from dataclasses import dataclass, field
import cv2
import matplotlib.pyplot as plt
import numpy as np


@dataclass
class NoiseResult:
    noiseSigma: dict = field(default_factory=dict)
    lowNoiseRatio: dict = field(default_factory=dict)
    highNoiseRatio: dict = field(default_factory=dict)
    blockNoiseMap: np.ndarray | None = None
    blockZMap: np.ndarray | None = None
    blockMask: np.ndarray | None = None
    score: float = 0.0
    verdict: str = ""


class NoiseDetector:
    CHANNEL_NAMES = ("B", "G", "R")

    def __init__(self, imageBgr: np.ndarray, blockSize: int = 64):
        if imageBgr.dtype != np.uint8:
            raise ValueError("Expected 8-bit image")
        if imageBgr.ndim == 2:
            imageBgr = cv2.cvtColor(imageBgr, cv2.COLOR_GRAY2BGR)
        self.image = imageBgr.astype(np.float32)
        self.gray = cv2.cvtColor(imageBgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
        self.blockSize = blockSize

    @staticmethod
    def HighFreqResidual(channel: np.ndarray, sigma: float = 1.0) -> np.ndarray:
        smooth = cv2.GaussianBlur(channel, (0, 0), sigmaX=sigma, sigmaY=sigma)
        return channel - smooth

    @classmethod
    def EstimateSigmaMad(cls, channel: np.ndarray, sigma: float = 1.0) -> float:
        res = cls.HighFreqResidual(channel, sigma=sigma)
        mad = float(np.median(np.abs(res - np.median(res))))
        # 0.67448975 is the median of the standard normal distribution |N(0, 1)|
        return mad / 0.67448975

    def ChannelNoiseStats(self) -> dict:
        stats = {}
        for i, name in enumerate(self.CHANNEL_NAMES):
            ch = self.image[:, :, i]
            est_sigma = self.EstimateSigmaMad(ch)
            abs_res = np.abs(self.HighFreqResidual(ch))
            med_res = float(np.median(abs_res)) + 1e-6

            stats[name] = {
                "sigma": est_sigma,
                "lowNoiseRatio": float(np.mean(abs_res < 0.25 * med_res)),
                "highNoiseRatio": float(np.mean(abs_res > 4.0 * med_res)),
            }
        return stats

    def BlockNoiseMap(self) -> tuple[np.ndarray, np.ndarray]:
        bs = self.blockSize
        rows, cols = self.gray.shape[0] // bs, self.gray.shape[1] // bs
        noise_map = np.zeros((rows, cols), dtype=np.float32)

        for r in range(rows):
            for c in range(cols):
                block = self.gray[r * bs : (r + 1) * bs, c * bs : (c + 1) * bs]
                noise_map[r, c] = self.EstimateSigmaMad(block)

        z_map = (noise_map - noise_map.mean()) / (noise_map.std() + 1e-9)
        return noise_map, z_map

    @staticmethod
    def BinarizeMap(zmap: np.ndarray) -> np.ndarray:
        abs_z = np.abs(zmap)
        m = cv2.normalize(abs_z, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
        _, mask = cv2.threshold(m, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        return cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))

    def Analyze(self) -> NoiseResult:
        res = NoiseResult()
        stats = self.ChannelNoiseStats()

        for name, ch_stats in stats.items():
            res.noiseSigma[name] = ch_stats["sigma"]
            res.lowNoiseRatio[name] = ch_stats["lowNoiseRatio"]
            res.highNoiseRatio[name] = ch_stats["highNoiseRatio"]

        res.blockNoiseMap, res.blockZMap = self.BlockNoiseMap()
        res.blockMask = self.BinarizeMap(res.blockZMap)

        mean_z_outliers = (
            float(np.mean(np.abs(res.blockZMap) > 1.5)) if res.blockZMap.size else 0.0
        )
        mean_low = float(np.mean(list(res.lowNoiseRatio.values())))
        mean_high = float(np.mean(list(res.highNoiseRatio.values())))

        sigmas = np.array(list(res.noiseSigma.values()), dtype=np.float32)
        channel_imbalance = float(np.std(sigmas) / (np.mean(sigmas) + 1e-6))

        score = (
            0.40 * min(mean_z_outliers / 0.40, 1.0)
            + 0.25 * min(mean_low / 0.75, 1.0)
            + 0.15 * min(mean_high / 0.35, 1.0)
            + 0.15 * min(channel_imbalance / 0.55, 1.0)
        )
        res.score = float(np.clip(score, 0.0, 1.0))

        if res.score > 0.65:
            res.verdict = "Likely edited"
        elif res.score > 0.40:
            res.verdict = "Suspicious"
        else:
            res.verdict = "No noise anomalies found"

        return res

    def Plot(self, result: NoiseResult | None = None):
        result = result or self.Analyze()
        fig, ax = plt.subplots(1, 3, figsize=(15, 4))

        names = list(result.noiseSigma.keys())
        vals = [result.noiseSigma[n] for n in names]
        ax[0].bar(names, vals, color=["b", "g", "r"])
        ax[0].set_title(f"Noise Sigma (score={result.score:.2f}: {result.verdict})")
        ax[0].set_ylabel("Estimated sigma")

        im = ax[1].imshow(result.blockZMap, cmap="coolwarm")
        ax[1].set_title("Block noise z-score")
        fig.colorbar(im, ax=ax[1])

        ax[2].imshow(result.blockMask, cmap="gray")
        ax[2].set_title("Binarized suspicious blocks")
        plt.tight_layout()
        plt.show()
