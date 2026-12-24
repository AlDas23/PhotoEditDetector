from extra.ImageLoader import ImageLoader
from detectors.HistogramDetector import HistogramDetector
from detectors.NoiseDetector import NoiseDetector
from detectors.FrequencyDetector import FrequencyDetector


class CLIMain:
    @staticmethod
    def RunTests(imgPath: str, showPlots: bool = True):
        loader = ImageLoader(imgPath)
        loader.loadImage()
        image = loader.getCopy()

        print(f"Photo Edit Detection - CLI")
        print(f"Image: {imgPath}")
        print("-" * 60)

        hd = HistogramDetector(image)
        hres = hd.Analyze()
        print("[1/3] HistogramDetector")
        print(f"  Verdict: {hres.verdict} (score: {hres.score:.3f})")
        for name in HistogramDetector.CHANNEL_NAMES:
            ebr = hres.emptyBinRatio.get(name, 0.0)
            rough = hres.roughness.get(name, 0.0)
            comb = hres.combScore.get(name, 0.0)
            low, high = hres.clipping.get(name, (0.0, 0.0))
            print(
                f"  {name}: emptyBinRatio={ebr:.3f} "
                f"roughness={rough:.3f} combScore={comb:.3f} "
                f"clipping=({low:.4f}, {high:.4f})"
            )
        if showPlots:
            hd.Plot(hres)

        print("-" * 60)

        nd = NoiseDetector(image)
        nres = nd.Analyze()
        print("[2/3] NoiseDetector")
        print(f"  Verdict: {nres.verdict} (score: {nres.score:.3f})")
        for name in NoiseDetector.CHANNEL_NAMES:
            sig = nres.noiseSigma.get(name, 0.0)
            low = nres.lowNoiseRatio.get(name, 0.0)
            high = nres.highNoiseRatio.get(name, 0.0)
            print(
                f"  {name}: noiseSigma={sig:.3f} "
                f"lowNoiseRatio={low:.3f} highNoiseRatio={high:.3f}"
            )
        if showPlots:
            nd.Plot(nres)

        print("-" * 60)

        fd = FrequencyDetector(image)
        fres = fd.Analyze()
        print("[3/3] FrequencyDetector")
        print(f"  Verdict: {fres.verdict} (score: {fres.score:.3f})")
        print(f"  resamplingPeak={fres.resamplingPeak:.3f}")
        print(f"  spectralPeakRatio={fres.spectralPeakRatio:.4f}")
        print(f"  spectrumSlope={fres.spectrumSlope:.4f}")
        print(f"  gridOffset={fres.gridOffset} gridStrength={fres.gridStrength:.3f}")
        print(f"  gridInconsistency={fres.gridInconsistency:.3f}")
        print("  doubleQuant (per DCT coeff):")
        for coeff, val in fres.doubleQuant.items():
            print(f"    {coeff}: {val:.3f}")
        print("  test scores:")
        for name, val in fres.scores.items():
            print(f"    {name}: {val:.3f}")
        if showPlots:
            fd.Plot(fres)

        print("-" * 60)
        print("Analysis complete.")
