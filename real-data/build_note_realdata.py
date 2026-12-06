"""Builds Real-data-research-note.pdf from the stage 2 outputs and figures/ (run make_figures_realdata.py first)."""
import os

from PIL import Image as PI
from reportlab.lib import colors
from reportlab.lib.fonts import addMapping
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import mm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import Image, KeepTogether, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

HERE = os.path.dirname(os.path.abspath(__file__))
FIG = os.path.join(HERE, "figures") + "/"
F = "/usr/share/fonts/truetype/noto/"
for n, f in [("NS", "NotoSans-Regular"), ("NSB", "NotoSans-Bold"), ("NSI", "NotoSans-Italic"), ("NSBI", "NotoSans-BoldItalic")]:
    pdfmetrics.registerFont(TTFont(n, F + f + ".ttf"))
addMapping("NS", 0, 0, "NS"); addMapping("NS", 1, 0, "NSB"); addMapping("NS", 0, 1, "NSI"); addMapping("NS", 1, 1, "NSBI")
ACC = colors.HexColor("#1b344a"); MUT = colors.HexColor("#5a6470"); RULE = colors.HexColor("#d5dade")


def st(**k):
    base = dict(fontName="NS", fontSize=9.6, leading=13.6, textColor=colors.HexColor("#1f2328"))
    base.update(k)
    return ParagraphStyle("x", **base)


body = st(spaceAfter=5); small = st(fontSize=8.2, leading=11, textColor=MUT)
h1 = ParagraphStyle("h1", fontName="NSB", fontSize=17, leading=21, textColor=ACC, spaceAfter=3)
h2 = ParagraphStyle("h2", fontName="NSB", fontSize=11.2, leading=15, textColor=ACC, spaceBefore=9, spaceAfter=4)
cell = st(fontSize=8.4, leading=11); cellb = ParagraphStyle("cb", parent=cell, fontName="NSB")
cap = st(fontSize=8.2, leading=11.2, textColor=MUT, spaceBefore=3, spaceAfter=8)
BL = st(leftIndent=10, bulletIndent=0, spaceAfter=3)
W = A4[0] - 36 * mm
LIU = "<link href='https://www.medrxiv.org/content/10.64898/2026.11.25.26368940v1.full' color='#1f5f8b'>Liu et al.</link>"


def img(p, w):
    a, b = PI.open(p).size
    return Image(p, width=w, height=w * b / a)


def table(rows, widths):
    data = [[Paragraph(c, cellb if i == 0 else cell) for c in r] for i, r in enumerate(rows)]
    t = Table(data, colWidths=widths, repeatRows=1)
    t.setStyle(TableStyle([("LINEABOVE", (0, 0), (-1, 0), 0.8, ACC), ("LINEBELOW", (0, 0), (-1, 0), 0.5, ACC),
                           ("LINEBELOW", (0, -1), (-1, -1), 0.8, ACC), ("LINEBELOW", (0, 1), (-1, -2), 0.25, RULE),
                           ("VALIGN", (0, 0), (-1, -1), "TOP"), ("TOPPADDING", (0, 0), (-1, -1), 2.5),
                           ("BOTTOMPADDING", (0, 0), (-1, -1), 2.5), ("LEFTPADDING", (0, 0), (-1, -1), 3),
                           ("RIGHTPADDING", (0, 0), (-1, -1), 3)]))
    return t


def bullets(items):
    return [Paragraph(b, BL, bulletText="•") for b in items]


s = []
s.append(Paragraph("Research update note", ParagraphStyle("k", fontName="NSB", fontSize=8.5, textColor=MUT, leading=11)))
s.append(Paragraph("The Liu et al. pipeline on public sleep recordings: a one-dimensional NIS+ coordinate, a per-recording offset and Kramers–Moyal readouts", h1))
s.append(Paragraph("Ronald Tse · Independent researcher, Singapore · 7 December 2026 · Embeddings as Scientific Instruments, Level 2 first pass", small))
s.append(Spacer(1, 8))

s.append(Paragraph("Summary", h2))
s.append(Paragraph(f"We ran the {LIU} pipeline on 111 public nights: SleepFM-Clinical embeddings at a 5-s step, 16 principal components, an NIS+ bottleneck, then per-night Kramers–Moyal (KM) fits. The ruler (PCA and NIS+) was fitted on 65 CAP Sleep Database nights, frozen and applied to 44 Sleep-EDFx hospital nights (22 temazepam/placebo pairs) and 2 Sleep-EDFx home nights. Extraction of the remaining 194 nights was stopped so that the analysis could run on what was available.", body))
s += bullets([
    "<b>The one-dimensional bottleneck reproduces, but only after the order parameter is normalized.</b> The effective information (EI) of the NIS+ package depends on how much of the tanh range the encoder uses. With scale-free EI on the CAP ruler, q* = 1, as in Liu et al.",
    "<b>Without per-night centring, psi measures the recording rather than sleep.</b> 99% of the variance of psi and 90% of PC1 lay between nights. Hospital nights sat at psi of about -2.4 in every stage, and the wake–N3 ordering differed between datasets.",
    "<b>After subtracting each night's mean embedding, psi is a sleep-depth coordinate shared across datasets.</b> Wake sat 1.9–2.0 within-night SD above N3 in CAP and hospital nights. In a separate 8-seed audit, 7 seeds learned the same coordinate (|r| 0.71–0.98), but in the main run only 2 of 5 seeds agreed with the psi used here.",
    "<b>Jumps on PC1 coincide with arousals; jumps on psi barely do.</b> PC1 jumps were 5.4 times enriched in CAP A3 phases and 2.7 times at stage changes. psi jumps were enriched 1.4 times in A3 and not detectably at stage changes (1.15, p = 0.12).",
    "<b>Temazepam replicates on hypnogram measures and on one psi timescale, not on jump rate.</b> Awakenings of at least 60 s fell by a median of 2 (p = 0.024; Liu et al.: -2, p = 0.018). On the night-centred ruler the psi relaxation time was 14–26% longer at all four lags (p = 0.019–0.033), and no psi jump rate fell (p = 0.34–1.0 at lag 1). On the uncentred ruler the unwhitened psi jump rate fell (8.8 to 7.4 per hour, p = 0.017), but the relaxation effect was absent.",
])

s.append(Paragraph("Data and pipeline", h2))
s.append(table([["Step", "Setting"],
                ["Recordings", "CAP Sleep Database: 16 no pathology, 33 NFLE, 9 insomnia, 5 narcolepsy, 2 bruxism. Sleep-EDFx telemetry: 22 subjects × temazepam and placebo. Sleep-EDFx cassette: 2 nights."],
                ["Embedding", "SleepFM-Clinical base, frozen; 5-s tokens; centre token of a 60-token (5-min) sliding window; 5-min non-overlapping chunks kept for comparison."],
                ["Ruler", "PCA16 on CAP centre tokens (57.2% of variance without centring, 51.2% with; Liu et al.: 60.4%). PCs divided by one common scale (PC1 SD). NIS+ from the <font name='NSI'>nisplus</font> package defaults: MLP encoder with tanh output, residual forward and backward dynamics, KDE inverse-density weights; 100,000 lag-1 pairs from 52 nights, 10 + 10 epochs; EI on 13 held-out nights."],
                ["KM", "Per night, lag 1 (5 s) unless stated. Drift: 28 bins, at least 18 per bin, WLS cubic. Diffusion: 16 bins, at least 40 per bin, quadratic. Jumps: |z| > 3 on whitened residuals, and a Gaussian plus asymmetric-Laplace mixture. Readouts are standardized with one pooled mean and SD from the ruler cohort."]],
               [24 * mm, W - 24 * mm]))

s.append(Paragraph("1. Bottleneck dimension", h2))
s.append(Paragraph("The package EI is the sum of a noise term, which uses the absolute prediction error in latent units, and a Jacobian term averaged over the full [-1, 1]<super>q</super> box. The occupied fraction changes with q and between rulers: 0.59–0.89 of the range at q = 1 and 0.45–0.56 at q = 16, but not monotonically (on the CAP ruler, 0.59 at q = 1 against 0.85 at q = 2). So raw EI partly measures scale. We added two scale-free versions: range-normalized (each latent mapped so that its 1–99% data range is [-1, 1], with the Jacobian averaged over the occupied box) and SD-normalized (error divided by the latent's SD, unweighted).", body))
s.append(KeepTogether([img(FIG + "fig_rd1_qscan.png", W),
                       Paragraph("<b>Figure 1.</b> Δeff(q) = eff(q) - eff(16), mean ± SD over 3 seeds; seeds whose latent collapsed (range fraction &lt; 0.05; one seed at q = 1 in the night-centred run) are excluded. Left: ruler fitted on the 44 hospital nights. Middle: CAP ruler. Right: CAP ruler with each night's mean embedding subtracted.", cap)]))
s.append(table([["Ruler", "q* (SD-normalized)", "Δeff(1) range / SD", "psi seed agreement"],
                ["Hospital nights (44)", "1", "1.19 / 1.20", "2 of 3 seeds, |r| 0.94"],
                ["CAP (65)", "1", "1.05 / 1.32", "4 of 5 seeds, |r| 0.95–0.99"],
                ["CAP, night-centred", "1", "1.23 / 1.35", "main run 2 of 5; audit 7 of 8, |r| 0.71–0.98 (1 collapsed)"]],
               [42 * mm, 30 * mm, 36 * mm, W - 108 * mm]))
s.append(Spacer(1, 4))
s.append(Paragraph("The SD-normalized curve peaks at q = 1 on all three rulers. The range-normalized curve also peaks at q = 1 on CAP. On the hospital and night-centred rulers its maximum is at q = 8 (1.25 versus 1.19 and 1.26 versus 1.23 at q = 1), within the seed spread (SD at q = 8 of 1.07 and 0.35). One of the three night-centred q = 1 seeds collapsed; the run summary, which includes it, reports q* = 8. The inverse-density weights make that version noisy, because a few high-weight points in sparse regions dominate the weighted error. Across the 7 non-collapsed audit seeds, EI correlated with the coordinate's stage separation (r = 0.78), so the more predictive coordinate was also the more sleep-like one.", body))

s.append(Paragraph("2. A per-recording offset dominates the uncentred ruler", h2))
s.append(Paragraph("On the CAP ruler without centring, psi was stable across seeds and correlated 0.80 with PC1, but it mostly encoded which recording a token came from. The variance of night means was 2.04, against a median within-night variance of 0.007. All 44 hospital nights sat near psi = -2.4 with a within-night SD of 0.07 (Figure 2A). Stage ordering was not shared: wake was above N3 in hospital and home nights but below it in CAP (Figure 2B). The offset is most likely set by montage and hardware, which differ between the databases. A slow, near-constant variable is exactly what an EI-maximizing bottleneck rewards. Subtracting each night's mean embedding before PCA removed the offset (between-night share 0.4%), and the stage profile then agreed across all three datasets (Figure 2C).", body))
s.append(KeepTogether([img(FIG + "fig_rd2_offset.png", W),
                       Paragraph("<b>Figure 2.</b> (A) Night mean of psi on the uncentred CAP ruler (pooled SD units); the bar is ± the median within-night SD. (B, C) Median over nights of the stage mean of psi, in within-night SD units from the night mean, before and after night-centring.", cap)]))
s.append(table([["Readout and ruler", "Between-night share", "Stage η², CAP / hospital", "Wake - N3 (within-night SD), CAP / hospital / home"],
                ["psi, CAP ruler", "0.988", "0.24 / 0.25", "-0.26 / 0.31 / 1.12"],
                ["PC1, CAP ruler", "0.90", "0.16 / 0.11", "1.05 / 0.97 / -0.32"],
                ["psi, night-centred", "0.004", "0.41 / 0.37", "1.89 / 2.00 / 1.34"],
                ["PC1, night-centred", "0.0", "0.02 / 0.05", "0.29 / 0.50 / 0.50"]],
               [36 * mm, 28 * mm, 36 * mm, W - 100 * mm]))
s.append(Spacer(1, 4))
s.append(Paragraph("After centring, PC1 no longer tracks stage (η² 0.02–0.05), and the KM fits below should be read with that in mind: PC1 becomes a fast, arousal-sensitive direction, while psi is the slow sleep-depth direction.", body))

s.append(KeepTogether([Paragraph("3. One night on the night-centred ruler", h2),
                       img(FIG + "fig_rd3_example.png", W),
                       Paragraph("<b>Figure 3.</b> CAP night n1. psi is low in N3, intermediate in N2 and high in wake and REM. Red points are |z| &gt; 3 residuals from that night's KM fit; they cluster in the fragmented final hours, not at each stage boundary. Bottom: CAP A-phases (A1–A3).", cap)]))

s.append(Paragraph("4. Kramers–Moyal readouts and jumps", h2))
s.append(table([["Night-centred, lag 1, medians", "PC1, CAP / hospital", "psi, CAP / hospital"],
                ["Relaxation time (s)", "11 / 11", "356 / 161"],
                ["Constant D2 (pooled SD² per s)", "0.051 / 0.020", "0.0017 / 0.0009"],
                ["d2; nights with d2 &lt; 0", "+0.016 / +0.011; 0% / 2%", "-0.0006 / -0.0026; 91% / 98%"],
                ["Density closure R²", "0.92 / 0.95", "0.47 / 0.30"],
                ["Single well in the drift potential", "100% / 100% of nights", "95% / 98% of nights"],
                ["Nights with 2 or more V<sub>eff</sub> minima", "0% / 0%", "14% / 25%"],
                ["Jumps |z| &gt; 3 per hour", "11.5 / 9.6", "17.4 / 13.0"],
                ["Mixture jump rate per hour", "93 / 62", "CAP fit at bound / 6.1"]],
               [54 * mm, 52 * mm, W - 106 * mm]))
s.append(Spacer(1, 4))
s += bullets([
    "<b>psi has negative d2 in almost every night, as the simulations predicted for a tanh-bounded readout.</b> d2 is scale-invariant, so this is not a units effect. Liu et al. report positive d2 in 65.2% of nights. On the uncentred ruler d2 was negative in only 50% of psi nights (CAP 54%, hospital 43%), so the sign also depends on the ruler.",
    "<b>psi is not Markov at 5 s.</b> Its relaxation time grew with lag on hospital nights: 161, 196, 241 and 341 s at 5, 10, 20 and 30 s. Its mixture jump rate rose with lag from 6 to 20 per hour. The match of the lag-1 hospital rate (6.1 per hour) to Liu et al.'s 5.63 per hour is therefore not informative.",
    "<b>Only PC1 fitted a single well in every night.</b> On night-centred psi the drift potential had a second minimum in at most 5% of nights (barriers below 0.0004), and V<sub>eff</sub> had 2 or more minima in 18% of nights, all with d2 &lt; 0, where the fitted D2 reaches its floor; we read these as fit artefacts, not states. Well depth is reported as the V<sub>eff</sub> confinement depth. Closure was poor for night-centred psi (0.36; chunks 0.48; PC1 0.94, medians over all nights) but good on the uncentred ruler (psi 0.94, chunks 0.96). Our closure compares V<sub>eff</sub> with -ln p directly; Liu et al.'s 0.80 versus 0.32 comes from forward simulation of the fitted SDE, so the values are not comparable.",
])
s.append(Paragraph("Whitened jumps were compared with independent event labels: hypnogram stage changes and the CAP A-phases scored by the database's experts (NREM only for A-phases). Enrichment is P(event | jump) / P(event) per night (Figure 4A). PC1 jumps were 2.7 times enriched at stage changes (90 nights, p = 5e-16), 5.4 times in A3 phases (p = 2e-12) and 1.4 times in A2, but depleted in A1 (0.5). psi jumps were 1.4 times enriched in A3 (p = 3e-4) and 1.3 times in A2, but not detectably at stage changes (1.15, p = 0.12). Large 5-s jumps therefore mark strong arousals on the fast coordinate, while the slow coordinate smooths them out.", body))
s.append(KeepTogether([img(FIG + "fig_rd4_jumps_temazepam.png", W),
                       Paragraph("<b>Figure 4.</b> (A) Per-night enrichment of |z| &gt; 3 jumps at hypnogram stage changes and in CAP A1–A3 phases, night-centred ruler, median and IQR over nights; 1 is chance. (B) Median psi relaxation time for placebo and temazepam nights at four lags, with paired Wilcoxon p values (22 pairs).", cap)]))

s.append(Paragraph("5. Temazepam against placebo", h2))
s.append(table([["Measure (22 pairs, Wilcoxon two-sided)", "This run (night-centred unless stated)", "Liu et al."],
                ["Awakenings of at least 60 s", "7 to 6.5, median Δ -2, 14 lower, p = 0.024", "median Δ -2, p = 0.018"],
                ["psi relaxation time, lag 5–30 s", "146 to 184 s at lag 1; 16–18 of 22 longer; p = 0.019–0.033", "not reported"],
                ["psi constant D2", "16 lower, p = 0.021", "d0 unaffected, p = 0.48"],
                ["psi jump rate, |z| &gt; 3 / mixture", "12.7 to 13.9 / 5.6 to 6.2 per h; p = 0.63 / 1.0", "true rate 5.63 to 4.71 per h, p = 4.9e-5 (one-sided)"],
                ["psi unwhitened jump rate", "7.4 to 7.8 per h, p = 0.34; uncentred: 8.8 to 7.4 per h, 14 lower, p = 0.017", "absolute rate 11.29 to 8.53 per h, p = 0.016"],
                ["PC1 jump rate, |z| &gt; 3", "10.0 to 9.1 per h, 15 lower, p = 0.039", "not reported"],
                ["psi well depth (V<sub>eff</sub>)", "p = 0.48", "unaffected, p = 0.82"],
                ["Spearman Δπ vs ΔNAW (psi)", "0.02", "0.09"]],
               [52 * mm, 70 * mm, W - 122 * mm]))
s.append(Spacer(1, 4))
s.append(Paragraph("On the night-centred ruler, the jump-rate effect that Liu et al. report as their main drug signature did not appear on psi at any lag or with any jump definition. On the uncentred CAP ruler, the unwhitened psi jump rate fell from 8.8 to 7.4 per hour (p = 0.017; p = 0.006 at lag 2), close to Liu et al.'s values, and the mixture rate gave p = 0.054; on that ruler, however, psi mainly encodes the recording. A weaker fall appeared on the fast PC1 coordinate on both rulers (p = 0.039 and 0.025). The most consistent drug effect in our data is slower relaxation of the sleep-depth coordinate, which is what a hypnotic that stabilizes sleep would be expected to do. It held at every lag, although the timescale itself depends on lag. On the uncentred CAP ruler, the relaxation effect disappeared (p = 0.48 at lag 1), so which ruler is used decides which effects are seen.", body))

s.append(Paragraph("6. CAP diagnosis groups", h2))
s.append(Paragraph("Against the 16 nights without pathology (Mann–Whitney, Benjamini–Hochberg within readout), no KM measure reached q &lt; 0.05 on the night-centred ruler. Awakenings were higher in NFLE (6 versus 2, p = 0.004), insomnia and narcolepsy. The PC1 mixture jump rate was higher in narcolepsy (114 versus 82 per hour, p = 0.004, q = 0.064), and psi d0 was higher in NFLE and narcolepsy (p = 0.012 and 0.015). On the uncentred ruler, four NFLE contrasts reached q &lt; 0.05 (q = 0.039–0.043): longer psi relaxation (221 versus 104 s), lower psi closure (0.79 versus 0.96), more awakenings and a higher chunk-psi mixture jump rate, on a coordinate dominated by per-night offsets. With 5–33 nights per group these are leads, not findings.", body))

s.append(Paragraph("Limitations", h2))
s.append(Paragraph("Only 111 of 305 nights were used, with 2 home nights, so the home-night results are anecdotal. The ruler was fitted on CAP, whose montage and pathology mix differ from Liu et al.'s hospital cohort. NIS+ settings are the package defaults, because Liu et al. do not report theirs. One q = 1 seed collapsed in each of two runs. Night-centring removes genuine between-night level differences, such as the temazepam shift in PC1 means seen in the pilot, so it suits within-night dynamics but not level comparisons. Mixture jump fits hit their bound on CAP psi. Tests were not corrected across the many readouts, lags and rulers examined, so single p values near 0.02–0.03 should be read as exploratory.", body))

s.append(KeepTogether([Paragraph("Next steps", h2), Paragraph("Fit the ruler on pooled CAP and hospital nights, and on CAP no-pathology nights only, to see how much the drug and group contrasts move. Replace per-night centring with per-recording channel normalization before embedding, so that level differences are kept. Fit KM at a lag where psi is close to Markov (a Chapman–Kolmogorov test) instead of at 5 s. Run the calibration from Part 4 of the simulation note, with placebo nights as the anchor. Finish extracting the remaining nights, mainly the home recordings, for a held-out replication.", body)]))

s.append(Paragraph("Reproducibility", h2))
s.append(Paragraph("Code is in paper-2/real-data of the <link href='https://github.com/ronaldlsr/embedding-dynamic' color='#1f5f8b'>embedding-dynamic repository</link>. run_pipeline.py extracts embeddings (SleepFM-Clinical weights are fetched by setup.sh and not redistributed). run_stage2.py fits the ruler and the KM readouts (TRAIN=cap CENTER=night, about 30 min on two cores). research_stage2.py runs the group, jump-event and variance analyses, seed_audit.py the 8-seed check, and make_figures_realdata.py and this script build the note. The per-night fits, q-scans and test tables for every ruler are stored next to the code.", body))


def deco(c, d):
    c.saveState(); c.setFont("NS", 7.5); c.setFillColor(MUT)
    c.drawString(18 * mm, 10 * mm, "Research update · Liu et al. pipeline on public sleep recordings · 7 December 2026")
    c.drawRightString(A4[0] - 18 * mm, 10 * mm, str(d.page)); c.restoreState()


doc = SimpleDocTemplate(os.path.join(HERE, "Real-data-research-note.pdf"), pagesize=A4, leftMargin=18 * mm, rightMargin=18 * mm,
                        topMargin=16 * mm, bottomMargin=18 * mm,
                        title="Research update: the Liu et al. pipeline on public sleep recordings", author="Ronald Tse")
doc.build(s, onFirstPage=deco, onLaterPages=deco)
print("built")
