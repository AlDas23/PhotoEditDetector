from dataclasses import dataclass, field
import cv2
import matplotlib.pyplot as plt
import numpy as np


@dataclass
class FrequencyResult:
    resamplingPeak: float = 0.0
    doubleQuant: dict = field(default_factory=dict)
    gridOffset: tuple = (0, 0)
    gridStrength: float = 0.0
    gridInconsistency: float = 0.0
    spectralPeakRatio: float = 0.0
    spectrumSlope: float = 0.0
    radialProfile: np.ndarray | None = None
    blockHfMap: np.ndarray | None = None
    blockZMap: np.ndarray | None = None
    blockMask: np.ndarray | None = None
    scores: dict = field(default_factory=dict)
    score: float = 0.0
    verdict: str = ""


class FrequencyDetector:
    DCT_COEFFS = ((0, 1), (1, 0), (1, 1), (0, 2), (2, 0))
    HIST_RANGE = 128

    def __init__(
        self,
        imageBgr: np.ndarray,
        blockSize: int = 64,
        ignoreJpegGrid: bool = True,
    ):
        if imageBgr.dtype != np.uint8:
            raise ValueError("Expected 8-bit image")
        if imageBgr.ndim == 2:
            imageBgr = cv2.cvtColor(imageBgr, cv2.COLOR_GRAY2BGR)
        self.image = imageBgr.astype(np.float32)
        self.gray = cv2.cvtColor(imageBgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
        self.blockSize = blockSize
        self.ignoreJpegGrid = ignoreJpegGrid

    def PeakRatio(self, signal: np.ndarray, minFreq: float = 0.01) -> float:
        signal = np.asarray(signal, dtype=np.float64)
        k = max(3, signal.size // 50)
        trend = np.convolve(signal, np.ones(k) / k, mode="same")
        signal = (signal - trend)[k:-k]
        if signal.size < 64:
            return 0.0

        spec = np.abs(np.fft.rfft(signal * np.hanning(signal.size)))
        freqs = np.fft.rfftfreq(signal.size)
        keep = freqs >= minFreq
        if self.ignoreJpegGrid:
            dist = np.abs(freqs * 8 - np.round(freqs * 8)) / 8
            keep &= dist > 1.5 / signal.size
        spec = spec[keep]
        return float(spec.max() / (np.median(spec) + 1e-9))

    def ResamplingPeak(self) -> float:
        g = self.gray
        d2x = np.abs(g[:, 2:] - 2 * g[:, 1:-1] + g[:, :-2]).mean(axis=0)
        d2y = np.abs(g[2:, :] - 2 * g[1:-1, :] + g[:-2, :]).mean(axis=1)
        return max(self.PeakRatio(d2x), self.PeakRatio(d2y))

    @staticmethod
    def DctMatrix(n: int = 8) -> np.ndarray:
        k, i = np.meshgrid(np.arange(n), np.arange(n), indexing="ij")
        d = np.cos((2 * i + 1) * k * np.pi / (2 * n)) * np.sqrt(2.0 / n)
        d[0, :] = np.sqrt(1.0 / n)
        return d

    def BlockDct(self) -> np.ndarray:
        h, w = (self.gray.shape[0] // 8) * 8, (self.gray.shape[1] // 8) * 8
        g = self.gray[:h, :w] - 128.0
        blocks = g.reshape(h // 8, 8, w // 8, 8).swapaxes(1, 2).reshape(-1, 8, 8)
        d = self.DctMatrix(8).astype(np.float32)
        return d @ blocks @ d.T

    @staticmethod
    def HistogramPeriodicity(
        hist: np.ndarray, padTo: int = 4096
    ) -> tuple[float, float]:
        """Returns (periodicity strength, fraction of non-harmonic peak energy)."""
        kernel = np.exp(-0.5 * (np.arange(-8, 9) / 3.0) ** 2)
        kernel /= kernel.sum()
        hist = hist - np.convolve(hist, kernel, mode="same")

        spec = np.abs(np.fft.rfft(hist, n=padTo)).astype(np.float32)
        freqs = np.fft.rfftfreq(padTo)
        band = freqs >= 0.02
        spec, freqs = spec[band], freqs[band]

        median = np.median(spec) + 1e-9
        strength = float(spec.max() / median)

        dilated = cv2.dilate(spec.reshape(1, -1), np.ones((1, 17), np.uint8))
        peaks = (spec == dilated.ravel()) & (spec > 8 * median)
        if peaks.sum() < 2:
            return strength, 0.0

        pf, pa = freqs[peaks], spec[peaks]
        f0 = pf[np.argmax(pa)]
        ratio = pf / f0
        nonHarmonic = np.abs(ratio - np.round(ratio)) * f0 > 0.006
        return strength, float(pa[nonHarmonic].sum() / pa.sum())

    def DoubleQuantization(self) -> dict:
        blocks = self.BlockDct()
        r = self.HIST_RANGE
        out = {}
        if blocks.shape[0] < 500:
            return {f"{u},{v}": 0.0 for u, v in self.DCT_COEFFS}

        for u, v in self.DCT_COEFFS:
            vals = np.round(blocks[:, u, v]).astype(int)
            hist = np.bincount(np.clip(vals, -r, r) + r, minlength=2 * r + 1).astype(
                np.float64
            )
            strength, nonHarm = self.HistogramPeriodicity(hist)
            out[f"{u},{v}"] = nonHarm if strength > 8.0 else 0.0
        return out

    @staticmethod
    def GridProfile(g: np.ndarray, axis: int) -> np.ndarray:
        d = np.abs(np.diff(g, axis=axis)).mean(axis=1 - axis)
        n = (d.size // 8) * 8
        return d[:n].reshape(-1, 8).mean(axis=0)

    def GridPhase(self, g: np.ndarray) -> tuple[tuple[int, int], float]:
        px, py = self.GridProfile(g, 1), self.GridProfile(g, 0)
        strength = max(
            px.max() / (np.median(px) + 1e-6), py.max() / (np.median(py) + 1e-6)
        )
        return ((int(px.argmax()) + 1) % 8, (int(py.argmax()) + 1) % 8), float(strength)

    def GridConsistency(self) -> tuple[tuple[int, int], float, float]:
        offset, strength = self.GridPhase(self.gray)
        bs = self.blockSize * 2
        rows, cols = self.gray.shape[0] // bs, self.gray.shape[1] // bs
        votes = []
        for r in range(rows):
            for c in range(cols):
                block = self.gray[r * bs : (r + 1) * bs, c * bs : (c + 1) * bs]
                phase, s = self.GridPhase(block)
                if s > 1.3:
                    votes.append((phase[0] - c * bs) % 8 * 8 + (phase[1] - r * bs) % 8)
        if strength < 1.15 or len(votes) < 4:
            return offset, strength, 0.0
        votes = np.array(votes)
        mode = np.bincount(votes).argmax()
        return offset, strength, float(np.mean(votes != mode))

    def SpectralPeaks(self) -> tuple[float, float, np.ndarray]:
        g = self.gray - self.gray.mean()
        h, w = g.shape
        n = min(h, w)
        top, left = (h - n) // 2, (w - n) // 2
        g = g[top : top + n, left : left + n]
        g = g * np.outer(np.hanning(n), np.hanning(n))

        power = np.fft.fftshift(np.abs(np.fft.fft2(g)) ** 2)
        logp = np.log10(power + 1e-9)

        yy, xx = np.indices(logp.shape)
        fy, fx = yy - n // 2, xx - n // 2
        rad = np.hypot(fy, fx).astype(int)
        nr = n // 2

        cnt = np.bincount(rad.ravel(), minlength=rad.max() + 1) + 1e-9
        mean = np.bincount(rad.ravel(), logp.ravel()) / cnt
        sq = np.bincount(rad.ravel(), (logp**2).ravel()) / cnt
        std = np.sqrt(np.maximum(sq - mean**2, 1e-12))
        profile = mean[:nr]

        z = (logp - mean[rad]) / std[rad]
        valid = (rad > 8) & (rad < nr) & (np.abs(fy) > 2) & (np.abs(fx) > 2)
        if self.ignoreJpegGrid and n >= 64:
            step = n / 8.0
            for f in (fy, fx):
                dist = np.abs(f / step - np.round(f / step)) * step
                valid &= dist > 2.0
        peakRatio = float(np.mean((z > 6.0) & valid)) if valid.any() else 0.0

        r = np.arange(4, nr)
        slope = (
            float(np.polyfit(np.log10(r), profile[4:nr], 1)[0]) if r.size > 2 else 0.0
        )
        return peakRatio, slope, profile

    def BlockHfMap(self) -> tuple[np.ndarray, np.ndarray]:
        bs = self.blockSize
        rows, cols = self.gray.shape[0] // bs, self.gray.shape[1] // bs
        hfMap = np.zeros((rows, cols), dtype=np.float32)

        win = np.outer(np.hanning(bs), np.hanning(bs)).astype(np.float32)
        f = np.fft.fftfreq(bs)
        radius = np.hypot(*np.meshgrid(f, f)) / 0.5
        mid = (radius > 0.15) & (radius < 0.40)
        high = radius > 0.65

        for r in range(rows):
            for c in range(cols):
                block = self.gray[r * bs : (r + 1) * bs, c * bs : (c + 1) * bs]
                p = np.abs(np.fft.fft2((block - block.mean()) * win)) ** 2
                hfMap[r, c] = np.log10((p[high].sum() + 1e-6) / (p[mid].sum() + 1e-6))

        zMap = (hfMap - hfMap.mean()) / (hfMap.std() + 1e-9)
        return hfMap, zMap

    @staticmethod
    def BinarizeMap(zmap: np.ndarray) -> np.ndarray:
        abs_z = np.abs(zmap)
        m = cv2.normalize(abs_z, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
        _, mask = cv2.threshold(m, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        return cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))

    def Analyze(self) -> FrequencyResult:
        res = FrequencyResult()

        res.resamplingPeak = self.ResamplingPeak()
        res.doubleQuant = self.DoubleQuantization()
        res.gridOffset, res.gridStrength, res.gridInconsistency = self.GridConsistency()
        res.spectralPeakRatio, res.spectrumSlope, res.radialProfile = (
            self.SpectralPeaks()
        )
        res.blockHfMap, res.blockZMap = self.BlockHfMap()
        res.blockMask = self.BinarizeMap(res.blockZMap)

        z_outliers = (
            float(np.mean(np.abs(res.blockZMap) > 2.5)) if res.blockZMap.size else 0.0
        )
        dq = float(np.mean(list(res.doubleQuant.values()))) if res.doubleQuant else 0.0

        res.scores = {
            "resampling": min(max(res.resamplingPeak - 7.0, 0.0) / 9.0, 1.0),
            "doubleQuant": min(dq / 0.5, 1.0),
            "gridInconsistency": min(max(res.gridInconsistency - 0.1, 0.0) / 0.3, 1.0),
            "spectralPeaks": min(res.spectralPeakRatio / 0.004, 1.0),
            "blockHf": min(z_outliers / 0.12, 1.0),
        }
        weights = {
            "resampling": 0.25,
            "doubleQuant": 0.15,
            "gridInconsistency": 0.20,
            "spectralPeaks": 0.15,
            "blockHf": 0.25,
        }
        weighted = sum(weights[k] * v for k, v in res.scores.items())
        strongest = 0.5 * max(res.scores.values())
        res.score = float(np.clip(max(weighted, strongest), 0.0, 1.0))

        if res.score > 0.65:
            res.verdict = "Likely edited"
        elif res.score > 0.40:
            res.verdict = "Suspicious"
        else:
            res.verdict = "No frequency anomalies found"
        return res

    def Plot(self, result: FrequencyResult | None = None):
        result = result or self.Analyze()
        fig, ax = plt.subplots(1, 4, figsize=(20, 4))

        names = list(result.scores.keys())
        ax[0].barh(names, [result.scores[n] for n in names], color="tab:orange")
        ax[0].set_xlim(0, 1)
        ax[0].set_title(f"Test scores (total={result.score:.2f}: {result.verdict})")

        ax[1].plot(result.radialProfile)
        ax[1].set_title(f"Radial log-power (slope={result.spectrumSlope:.2f})")
        ax[1].set_xlabel("Radius (frequency)")

        im = ax[2].imshow(result.blockZMap, cmap="coolwarm")
        ax[2].set_title("Block HF-ratio z-score")
        fig.colorbar(im, ax=ax[2])

        ax[3].imshow(result.blockMask, cmap="gray")
        ax[3].set_title("Binarized suspicious blocks")
        plt.tight_layout()
        plt.show()
