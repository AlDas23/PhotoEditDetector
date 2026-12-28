import textwrap
from tkinter import *
from tkinter import ttk, filedialog
from tkinter.scrolledtext import ScrolledText
from threading import Thread

import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg

from extra.ImageLoader import ImageLoader
from detectors.HistogramDetector import HistogramDetector, HistogramResult
from detectors.NoiseDetector import NoiseDetector, NoiseResult
from detectors.FrequencyDetector import FrequencyDetector, FrequencyResult


class App:
    def __init__(self):
        self.root = Tk()
        self.root.title("Photo Edit Detector")
        self.root.geometry("720x580")
        self.root.minsize(640, 480)

        self.image_path = StringVar(value="")
        self._busy = False
        self._plot_data = []
        self._plots_rendered = False
        self._previous_size = None

        self._build_ui()

    def _build_ui(self):
        self.main_page = ttk.Frame(self.root, padding=12)
        self.plots_page = ttk.Frame(self.root, padding=12)
        self._build_main_page(self.main_page)
        self._build_plots_page(self.plots_page)
        self.main_page.pack(fill=BOTH, expand=True)

    def _build_main_page(self, container):

        top = ttk.Frame(container)
        top.pack(fill=X, pady=(0, 10))

        ttk.Label(top, text="Image:").pack(side=LEFT)
        self.path_entry = ttk.Entry(top, textvariable=self.image_path, state="readonly")
        self.path_entry.pack(side=LEFT, fill=X, expand=True, padx=(6, 6))
        self.browse_btn = ttk.Button(top, text="Browse...", command=self.select_image)
        self.browse_btn.pack(side=LEFT)

        actions = ttk.Frame(container)
        actions.pack(fill=X, pady=(0, 10))

        self.run_btn = ttk.Button(
            actions, text="Run Tests", command=self.run_tests, state=DISABLED
        )
        self.run_btn.pack(side=LEFT)

        self.plots_btn = ttk.Button(
            actions,
            text="Show results plots",
            command=self.show_plots_page,
            state=DISABLED,
        )
        self.plots_btn.pack(side=LEFT, padx=(8, 0))

        ttk.Label(container, text="Results:").pack(anchor=W)
        self.results = ScrolledText(
            container, wrap=WORD, height=18, font=("Consolas", 10)
        )
        self.results.pack(fill=BOTH, expand=True, pady=(4, 10))

        self.status = ttk.Label(
            container, text="No image selected.", relief=SUNKEN, anchor=W
        )
        self.status.pack(fill=X)

    def _build_plots_page(self, container):
        ttk.Button(container, text="Back", command=self.show_main_page).pack(
            anchor=W, pady=(0, 10)
        )

        body = ttk.Frame(container)
        body.pack(fill=BOTH, expand=True)

        self.plots_canvas = Canvas(body, highlightthickness=0)
        scrollbar = ttk.Scrollbar(
            body, orient=VERTICAL, command=self.plots_canvas.yview
        )
        self.plots_canvas.configure(yscrollcommand=scrollbar.set)
        scrollbar.pack(side=RIGHT, fill=Y)
        self.plots_canvas.pack(side=LEFT, fill=BOTH, expand=True)

        self.plots_frame = ttk.Frame(self.plots_canvas)
        window = self.plots_canvas.create_window(
            (0, 0), window=self.plots_frame, anchor=NW
        )

        self.plots_frame.bind(
            "<Configure>",
            lambda e: self.plots_canvas.configure(
                scrollregion=self.plots_canvas.bbox("all")
            ),
        )
        self.plots_canvas.bind(
            "<Configure>",
            lambda e: self.plots_canvas.itemconfigure(window, width=e.width),
        )

    def show_plots_page(self):
        self.main_page.pack_forget()
        self.plots_page.pack(fill=BOTH, expand=True)


        self.root.update_idletasks()
        width, height = self.root.winfo_width(), self.root.winfo_height()
        if width < 1100:
            self._previous_size = (width, height)
            self.root.geometry(f"1100x{max(height, 750)}")

        for event in ("<MouseWheel>", "<Button-4>", "<Button-5>"):
            self.root.bind_all(event, self._on_mousewheel)

        if not self._plots_rendered:
            self._render_plots()
        self.plots_canvas.yview_moveto(0)

    def show_main_page(self):
        for event in ("<MouseWheel>", "<Button-4>", "<Button-5>"):
            self.root.unbind_all(event)

        self.plots_page.pack_forget()
        self.main_page.pack(fill=BOTH, expand=True)

        if self._previous_size:
            width, height = self._previous_size
            self.root.geometry(f"{width}x{height}")
            self._previous_size = None

    def _on_mousewheel(self, event):
        up = event.num == 4 or event.delta > 0
        self.plots_canvas.yview_scroll(-3 if up else 3, "units")

    def _render_plots(self):
        for name, detector, result in self._plot_data:
            section = ttk.LabelFrame(self.plots_frame, text=name, padding=6)
            section.pack(fill=X, pady=(0, 10))
            try:
                with plt.rc_context({"font.size": 8, "axes.titlesize": 9}):
                    fig = detector.Plot(result)
                    for ax in fig.axes:
                        ax.set_title(textwrap.fill(ax.get_title(), 24))
                plt.close(fig)
                fig.set_layout_engine("tight")
                canvas = FigureCanvasTkAgg(fig, master=section)
                canvas.get_tk_widget().configure(height=420)
                canvas.get_tk_widget().pack(fill=X)
                canvas.draw()
            except Exception as exc:
                ttk.Label(section, text=f"Could not plot: {exc}").pack(anchor=W)
        self._plots_rendered = True

    def _clear_plots(self):
        self._plot_data = []
        self._plots_rendered = False
        self.plots_btn.state(["disabled"])
        for child in self.plots_frame.winfo_children():
            child.destroy()

    def Start(self):
        self.root.mainloop()

    def select_image(self):
        path = filedialog.askopenfilename(
            title="Select an image",
            filetypes=[
                ("Images", "*.png *.jpg *.jpeg *.bmp *.tif *.tiff *.webp"),
                ("All files", "*.*"),
            ],
        )
        if not path:
            return
        self.image_path.set(path)
        self.run_btn.state(["!disabled"])
        self.status.config(text=f"Selected: {path}")
        self.results.delete("1.0", END)
        self._clear_plots()

    def run_tests(self):
        if self._busy or not self.image_path.get():
            return
        self._busy = True
        self.run_btn.state(["disabled"])
        self.browse_btn.state(["disabled"])
        self.status.config(text="Running detectors...")
        self.results.delete("1.0", END)
        self._clear_plots()
        Thread(target=self._run_all, daemon=True).start()

    def _run_all(self):
        path = self.image_path.get()
        error = None
        blocks = []
        plot_data = []
        try:
            loader = ImageLoader(path)
            loader.loadImage()
            image = loader.getCopy()

            detectors = [
                ("HistogramDetector", HistogramDetector(image)),
                ("NoiseDetector", NoiseDetector(image)),
                ("FrequencyDetector", FrequencyDetector(image)),
            ]

            for name, det in detectors:
                result = det.Analyze()
                blocks.append((name, result))
                plot_data.append((name, det, result))
        except Exception as exc:
            error = str(exc)
        finally:
            self._busy = False

        if error:
            self.root.after(0, self._show_error, error)
        else:
            self.root.after(0, self._show_results, blocks)
            self.root.after(0, self._enable_plots, plot_data)
        self.root.after(0, self._enable_run)

    def _enable_run(self):
        self.run_btn.state(["!disabled"])
        self.browse_btn.state(["!disabled"])

    def _enable_plots(self, plot_data):
        self._plot_data = plot_data
        self.plots_btn.state(["!disabled"])

    def _show_error(self, message):
        self.status.config(text="Error.")
        self.results.insert(END, f"Error: {message}\n")

    def _overall_verdict(self, mean_score):
        if mean_score > 0.65:
            return "Likely edited"
        if mean_score > 0.40:
            return "Suspicious"
        return "No edit traces found"

    def _show_results(self, blocks):
        lines = []
        lines.append("Photo Edit Detection - Results")
        lines.append(f"Image: {self.image_path.get()}")
        lines.append("-" * 60)

        total = 0.0
        for name, res in blocks:
            lines.append(f"[{name}]")
            lines.append(f"  Verdict: {res.verdict}  (score: {res.score:.3f})")
            total += res.score

            if isinstance(res, HistogramResult):
                for ch in HistogramDetector.CHANNEL_NAMES:
                    ebr = res.emptyBinRatio.get(ch, 0.0)
                    rough = res.roughness.get(ch, 0.0)
                    comb = res.combScore.get(ch, 0.0)
                    low, high = res.clipping.get(ch, (0.0, 0.0))
                    lines.append(
                        f"  {ch}: emptyBinRatio={ebr:.3f} "
                        f"roughness={rough:.3f} combScore={comb:.3f} "
                        f"clipping=({low:.4f}, {high:.4f})"
                    )
            elif isinstance(res, NoiseResult):
                for ch in NoiseDetector.CHANNEL_NAMES:
                    sig = res.noiseSigma.get(ch, 0.0)
                    low = res.lowNoiseRatio.get(ch, 0.0)
                    high = res.highNoiseRatio.get(ch, 0.0)
                    lines.append(
                        f"  {ch}: noiseSigma={sig:.3f} "
                        f"lowNoiseRatio={low:.3f} highNoiseRatio={high:.3f}"
                    )
            elif isinstance(res, FrequencyResult):
                lines.append(f"  resamplingPeak={res.resamplingPeak:.3f}")
                lines.append(f"  spectralPeakRatio={res.spectralPeakRatio:.4f}")
                lines.append(f"  spectrumSlope={res.spectrumSlope:.4f}")
                lines.append(
                    f"  gridOffset={res.gridOffset} "
                    f"gridStrength={res.gridStrength:.3f} "
                    f"gridInconsistency={res.gridInconsistency:.3f}"
                )
                lines.append("  doubleQuant (per DCT coeff):")
                for coeff, val in res.doubleQuant.items():
                    lines.append(f"    {coeff}: {val:.3f}")
                lines.append("  test scores:")
                for sname, val in res.scores.items():
                    lines.append(f"    {sname}: {val:.3f}")

            lines.append("")

        mean_score = total / len(blocks) if blocks else 0.0
        lines.append("-" * 60)
        lines.append(f"Mean score: {mean_score:.3f}")
        lines.append(f"Overall verdict: {self._overall_verdict(mean_score)}")

        self.results.insert(END, "\n".join(lines))
        self.status.config(
            text=f"Done. Mean score: {mean_score:.3f} - {self._overall_verdict(mean_score)}"
        )
