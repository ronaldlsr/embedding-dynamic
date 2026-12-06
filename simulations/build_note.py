import os; os.makedirs("/tmp/note", exist_ok=True)
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from reportlab.lib.pagesizes import A4
from reportlab.platypus import (SimpleDocTemplate, Paragraph, Spacer, Image, Table, TableStyle, KeepTogether)
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib import colors
from reportlab.lib.units import mm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.lib.fonts import addMapping
from PIL import Image as PI
import pandas as pd
P="/home/user/workspace/projects/sleepdynamics-X0qYC_j0QzSM7h_4Q5eg8g/files/paper-2/"
D=P+"diffusion-suite/"; M=P+"observation-maps/"
F="/usr/share/fonts/truetype/noto/"
for n,f in [("NS","NotoSans-Regular"),("NSB","NotoSans-Bold"),("NSI","NotoSans-Italic"),("NSBI","NotoSans-BoldItalic")]:
    pdfmetrics.registerFont(TTFont(n,F+f+".ttf"))
addMapping("NS",0,0,"NS");addMapping("NS",1,0,"NSB");addMapping("NS",0,1,"NSI");addMapping("NS",1,1,"NSBI")

def eq(tex, name, fs=13):
    fig=plt.figure(figsize=(0.01,0.01)); fig.text(0,0,f"${tex}$",fontsize=fs)
    p=f"/tmp/note/{name}.png"; fig.savefig(p,dpi=300,bbox_inches="tight",pad_inches=0.03,transparent=True); plt.close(fig); return p
def img(p, w):
    W,H=PI.open(p).size; return Image(p, width=w, height=w*H/W)

ACC=colors.HexColor("#1b344a"); MUT=colors.HexColor("#5a6470"); RULE=colors.HexColor("#d5dade")
def st(**k):
    base=dict(fontName="NS",fontSize=9.6,leading=13.6,textColor=colors.HexColor("#1f2328")); base.update(k); return ParagraphStyle("x",**base)
body=st(spaceAfter=5); small=st(fontSize=8.2,leading=11,textColor=MUT)
h1=ParagraphStyle("h1",fontName="NSB",fontSize=17,leading=21,textColor=ACC,spaceAfter=3)
h2=ParagraphStyle("h2",fontName="NSB",fontSize=11.2,leading=15,textColor=ACC,spaceBefore=9,spaceAfter=4)
cell=st(fontSize=8.4,leading=11); cellb=ParagraphStyle("cb",parent=cell,fontName="NSB")
cap=st(fontSize=8.2,leading=11.2,textColor=MUT,spaceBefore=3,spaceAfter=8)

def table(rows, widths):
    data=[[Paragraph(c,cellb if i==0 else cell) for c in r] for i,r in enumerate(rows)]
    t=Table(data,colWidths=widths,repeatRows=1)
    t.setStyle(TableStyle([("LINEABOVE",(0,0),(-1,0),0.8,ACC),("LINEBELOW",(0,0),(-1,0),0.5,ACC),
        ("LINEBELOW",(0,-1),(-1,-1),0.8,ACC),("LINEBELOW",(0,1),(-1,-2),0.25,RULE),
        ("VALIGN",(0,0),(-1,-1),"TOP"),("TOPPADDING",(0,0),(-1,-1),2.5),("BOTTOMPADDING",(0,0),(-1,-1),2.5),
        ("LEFTPADDING",(0,0),(-1,-1),3),("RIGHTPADDING",(0,0),(-1,-1),3)]))
    return t

W=A4[0]-36*mm
E1=eq(r"dx=f(x)\,dt+\sqrt{2D(x)}\,dW+dJ,\qquad f(x)=ax-bx^{3},\qquad D(x)=d_0+d_1x+d_2x^{2}","e1")
E2=eq(r"D^{(2)}_{\mathrm{est}}(x)\;\approx\;D\,[\,1+f'(x)\,\tau\,]\;\;\Rightarrow\;\; d_2\approx-3D\tau","e2")
E3=eq(r"D^{(1)}(x)=\frac{\langle\Delta x\,|\,x\rangle}{\tau},\qquad D^{(2)}(x)=\frac{\langle\Delta x^{2}|x\rangle-\langle\Delta x|x\rangle^{2}}{2\tau}","e3")

s=[]
s.append(Paragraph("Research update note",ParagraphStyle("k",fontName="NSB",fontSize=8.5,textColor=MUT,leading=11)))
s.append(Paragraph("Calibrating Kramers–Moyal inference on a Landau–Ginzburg jump-diffusion: direct observation, observation maps, PCA and a trained encoder",h1))
s.append(Paragraph("Ronald Tse · Independent researcher, Singapore · 6 December 2026 · Embeddings as Scientific Instruments, Level 1 calibration, steps 0 to 0d",small))
s.append(Spacer(1,8))
s.append(Paragraph("Summary",h2))
s.append(Paragraph("Effective stochastic equations are now being fitted to coordinates learned by sleep foundation models, and their barrier height, noise shape and jump rate read as physiology. We asked how well the standard Kramers–Moyal (KM) pipeline recovers these quantities on simulated systems where the true law is known: first under direct observation (Part 1), then after the same paths pass through controlled observation maps and a 64-dimensional lift with PCA (Part 2), and finally through a small trained autoencoder at three true noise levels (Part 3). The systems are a double well, a single well with state-dependent noise and a double well with Poisson jumps, with constant-noise and jump-free nulls (32 seeds each).",body))
BL=st(leftIndent=10,bulletIndent=0,spaceAfter=3)
s.append(Paragraph("<b>Part 1, direct observation</b>",st(spaceBefore=2,spaceAfter=3)))
for b in ["<b>Barrier height depends on lag.</b> At a lag equal to the local relaxation time, the fitted barrier was 0.064 against a true 0.25.",
          "<b>State-dependent noise appears where there is none.</b> Overlapping increments inflate the false-positive rate of the standard F-test to 56% on a constant-noise null; with non-overlapping increments it is 3–6%.",
          "<b>Threshold jump detection is dominated by false alarms at fine sampling.</b> A 3σ rule flags 0.27% of Gaussian steps, which outnumbers true jumps at the jump rate simulated here."]:
    s.append(Paragraph(b,BL,bulletText="•"))
s.append(Paragraph("<b>Part 2, observation maps and PCA</b>",st(spaceBefore=4,spaceAfter=3)))
for b in ["<b>The slow timescale survives most maps; the KM coefficients do not.</b> The implied timescale stayed within 2% of baseline under monotone maps, moderate noise and PC1 of a noisy lift. On the same paths the fitted barrier ranged from 0.009 to 8.8 times baseline.",
          "<b>The sign of d<sub>2</sub> is set by the readout.</b> A saturating map made d<sub>2</sub> negative in every seed, including the system whose true d<sub>2</sub> is positive. An expanding map made it positive in every seed of both systems whose true d<sub>2</sub> is zero.",
          "<b>A second state can be created or lost.</b> tanh(2x) gave two wells in the stationary density of both single-well systems in every seed. With strong fast nuisance, PC1 followed the nuisance and the true double well was missed in every seed.",
          "<b>Most excess jump flags come from a failed diffusion fit.</b> Flag rates rose up to 173-fold on jump-free paths, at the samples where the fitted quadratic D is zero or negative."]:
    s.append(Paragraph(b,BL,bulletText="•"))
s.append(Paragraph("<b>Part 3, trend and a trained encoder</b>",st(spaceBefore=4,spaceAfter=3)))
for b in ["<b>Ordering across noise levels survives; magnitudes do not.</b> Barrier/D and the timescale fell in the right order under every map and under a trained autoencoder. The autoencoder's barrier/D was about twice the truth, and the raw barrier showed a trend where the truth is flat.",
          "<b>The autoencoder and PC1 disagree on the sign of d<sub>2</sub>.</b> It was +0.11 to +0.15 for the autoencoder and -0.06 to -0.16 for PC1, against a truth of zero.",
          "<b>With strong nuisance, the encoder was unreliable.</b> PC1 and one autoencoder initialisation followed the nuisance; the other four recovered part of the latent, with timescales that varied by initialisation."]:
    s.append(Paragraph(b,BL,bulletText="•"))

s.append(Paragraph("Model and estimators",h2))
s.append(Paragraph("All systems are written in Itô form, so the infinitesimal KM coefficients equal <i>f</i> and <i>D</i> exactly (plus λ<i>s</i><super>2</super>/2 in the second coefficient when jumps are present):",body))
s.append(img(E1,W*0.82)); s.append(Spacer(1,4))
s.append(table([["ID","Role","Parameters"],
 ["N0","Null: constant noise","OU, a = -1 (restoring rate 1), D = 0.5, exact update"],
 ["S1","Double well; jump-free null","a = b = 1 (barrier 0.25), D = 0.125, barrier/D = 2"],
 ["S2","True state-dependent noise","a = -1, b = 0; d<sub>0</sub> = 0.5, d<sub>1</sub> = -0.1, d<sub>2</sub> = 0.1"],
 ["S3","Jump-diffusion","S1 plus compound-Poisson jumps, λ = 0.05, size ~ N(0, 0.8<super>2</super>)"]],[14*mm,48*mm,W-62*mm]))
s.append(Spacer(1,6))
s.append(Paragraph("Paths were integrated by Euler–Maruyama (internal step 0.001, saved step 0.02, burn-in 20 units) from per-seed PCG64 streams. Conditional moments were computed in 21 equal-width bins (at least 50 pairs per bin) at lag τ:",body))
s.append(img(E3,W*0.66)); s.append(Spacer(1,4))
s.append(Paragraph("Drift was fitted with a cubic and diffusion with a quadratic. State dependence was tested with a nested F-test (quadratic vs constant). Jumps were flagged when the whitened residual exceeded 3, and jump rate and size were also estimated from the fourth and sixth moments. As a first check (step 0), the same estimator was run on an OU process with rate 1 and D = 0.5 (seeds 4100–4131): at T = 1,000 and lag 0.02 it returned a rate of 1.003 ± 0.050 and D = 0.5000 ± 0.0033 (mean ± SD over seeds).",body))

s.append(KeepTogether([Paragraph("Generator checks",h2),table([["Check","Measured","Reference"],
 ["S1 stationary variance","0.8497","0.8521 (Boltzmann integral)"],
 ["S2 stationary variance","0.5586","0.5521 (Itô stationary density)"],
 ["S1 mean residence, core -0.5 to +0.5","30.9 (about 1,000 events)","31.7 exact mean first passage; 32.8 Kramers"],
 ["S3 realised jump rate","0.0498","0.05"],
 ["Step size, coupled path, h vs h/2","RMS difference 0.0004 (S1), 0.0019 (S2)","Path SD 0.86 and 0.83"],
 ["Part 2 latent paths vs Part 1 paths","Maximum absolute difference 0.0","Identical draws"],
 ["Slowest timescale t<sub>2</sub>, S1 (lag 6)","17.03","17.60 (generator eigenvalue)"],
 ["t<sub>2</sub>, N0 and S2 (lag 0.6)","0.991 and 0.973","1.000 and 1.000"],
 ["S1 switch rate per 1,000 units","31.5","31.5 (from mean first passage 31.7)"]],[58*mm,50*mm,W-108*mm])]))


s.append(KeepTogether([Paragraph("Comparison with Liu et al.",h2),
 Paragraph("Results and figures follow the order of the Liu et al. preprint (<link href='https://www.medrxiv.org/content/10.64898/2026.11.25.26368940v1.full' color='#1f5f8b'>medRxiv, November 2026</link>) so each quantity can be read against its counterpart. The difference is that here the true law is known. Part 2 repeats the same order on mapped data.",body),
 table([["Part 1","Part 2","Liu et al.","Quantity"],
  ["Figure 1","Figure 5","Fig. 1B","Order-parameter trajectory and fluctuation amplitude"],
  ["Figure 2","Figure 6","Figs. 2A, 3C","Symmetric quartic potential (minimum = 0), well depth; Part 2 adds the implied timescale"],
  ["Figure 3","Figure 7","Figs. 3A–B, 2B","Quadratic diffusion coefficients and the D<super>(2)</super>(x) profile"],
  ["Figure 4","Figure 8","Figs. 2C–D, 3D, 4C","Whitened jump flags, hit rate and jump rate"],
  ["n/a","Figure 10","Fig. 3C–D (length matched)","Trend across true noise levels (Part 3); no counterpart in the preprint"]],[20*mm,20*mm,32*mm,W-72*mm])]))

s.append(Paragraph("Part 1. Results under direct observation",h2))
s.append(Paragraph("<b>Order-parameter trajectories.</b> The double well S1 switches between wells at about x = ±1, and its stationary density matches theory (Figure 1A). S2 fluctuates in a single, slightly skewed well (Figure 1B), and S3 shows the same two wells with occasional large displacements (Figure 1C). The path SD per seed had a median of 0.91 for S1 and S3 and 0.75 for S2 (Figure 1D). This plays the role of the fluctuation amplitude in Liu et al. Fig. 1B, but here there are no sleep stages to stratify by.",body))
s.append(KeepTogether([Spacer(1,4),img(D+"fig1_trajectory.png",W),
 Paragraph("<b>Figure 1.</b> (A–C) One 200-unit path (seed 5100) per system with the pooled stationary density (bars: simulation over 32 seeds and 1,000 units; line: Itô theory for the continuous part). (D) SD of x per seed, T = 1,000. Compare Liu et al. Fig. 1B.",cap)]))

s.append(Paragraph("<b>Potential well.</b> Potentials are drawn as in Liu et al. Fig. 2A: symmetric quartic wells, minimum shifted to zero, so the barrier equals the well depth. S1 is that model with ρ = μ = 1 and h = 0. At lag 0.02 and T = 1,000 the fitted linear and cubic drift coefficients were 0.957 ± 0.050 and -0.971 (truth 1 and -1). With the dynamics fixed, the fitted barrier fell steeply with lag (Figure 2A), the same direction as the early-to-late-night shallowing reported in the preprint:",body))
s.append(table([["Lag","Linear coefficient (truth 1)","Barrier, median (truth 0.25)"],
 ["0.02","0.957","0.236"],["0.1","0.846","0.204"],["0.5","0.501","0.118"],["1.0","0.297","0.064"]],[25*mm,60*mm,60*mm]))
s.append(Spacer(1,5))
s.append(Paragraph("Record length sets the spread (Figures 2B–C), the analogue of the length-matched well depth in Liu et al. Fig. 3C. With 50-unit records (about 1.5 switches per path), 3 of 32 fits lost bistability and single-seed barriers ranged from 0 to 0.50, median 0.18. At 1,000 units they ranged from 0.21 to 0.26. The potential read from the stationary density, U = -ln p, was recovered for S1 (barrier 1.98 against ΔV/D = 2.0), and jumps lowered it only to 1.93 (Figure 2D).",body))
s.append(KeepTogether([Spacer(1,4),img(D+"fig2_potential.png",W*0.86),
 Paragraph("<b>Figure 2.</b> S1 potential, minimum shifted to zero. (A) Cubic drift fit, median over 32 seeds (T = 1,000) at four lags; the tilt term is omitted as in the preprint. (B) One fitted potential per seed at lag 0.02 for T = 50 and T = 1,000. (C) Barrier per seed by record length; the dotted line is the truth. (D) Stationary potential -ln p for S1 and S3, pooled, against jump-free theory. Compare Liu et al. Figs. 2A and 3C.",cap)]))

s.append(KeepTogether([Paragraph("<b>Diffusion geometry.</b> Fitted d<sub>2</sub> is the quantity Liu et al. report as positive in 65.2% of nights (Fig. 3A). Here, at lag 0.02 and T = 1,000, d<sub>2</sub> was positive in 47% of N0 seeds, 0% of S1, 100% of S2 and 13% of S3 (Figure 3A). The additive double well gives a small but consistent negative d<sub>2</sub>, which the first-order finite-lag correction predicts:",body),img(E2,W*0.55)]))
s.append(Spacer(1,3))
s.append(Paragraph("This predicts -0.0075 at lag 0.02; the fit gave -0.0061, and by lag 1 the S1 median reached -0.061. In a quartic well the artefact is negative, whereas the preprint reports positive curvature in most nights, so it does not explain that finding on its own. It does mean a measured d<sub>2</sub> needs this correction before interpretation. True state dependence (S2, the analogue of the U-shaped profile in Liu et al. Fig. 3B) was recovered at short lag (median d<sub>1</sub> = -0.097, d<sub>2</sub> = 0.095) but shrank toward zero by lag 1 (-0.025, 0.012) (Figure 3B).",body))
s.append(Paragraph("The standard F-test for state-dependent noise rejected in 3% of N0 seeds at lag 0.02 but in 19%, 41% and 56% at lags 0.1, 0.5 and 1 when overlapping increments were used (Figure 3C). With non-overlapping increments it stayed at 3–6%, so the inflation comes from correlated bin estimates, not from the noise law. S1 was flagged in 84% of seeds at lag 0.02 and in all seeds at lag 0.1. Finally, in S2 the state-dependent noise moves the minimum of U = -ln p from 0 to 0.08 and skews the well, although the drift is symmetric (Figure 3D). Well shape can therefore reflect the noise law as well as the forces.",body))
s.append(KeepTogether([Spacer(1,4),img(D+"fig3_diffusion.png",W*0.86),
 Paragraph("<b>Figure 3.</b> (A) Fitted d<sub>2</sub> per seed at lags 0.02 and 1 (T = 1,000); bars are medians, dotted lines the truth. (B) S2 diffusion profile: truth, binned estimates and the quadratic at median coefficients. (C) Fraction of seeds where the quadratic-vs-constant F-test gives p &lt; 0.05, overlapping (solid) and non-overlapping (dashed) increments; the dotted line marks 5%. (D) S2: drift potential divided by d<sub>0</sub>, Itô -ln p with D(x), and simulation. Compare Liu et al. Figs. 3A–B.",cap)]))

s.append(Paragraph("<b>Jumps.</b> On the constant-noise null, 0.28% of steps exceeded the threshold at lag 0.02, the Gaussian two-sided tail, giving 0.14 flags per time unit (Figure 4A). In S3 the detector caught 77% of true jumps, yet false flags (0.074 per unit) still outnumbered true jumps (0.05) in every seed (Figure 4B). Moment-based estimates of the jump rate were biased even at T = 1,000 (median λ 0.096 per path; 0.079 pooled, against 0.05) and failed on 50-unit records (median 0.75) (Figure 4C). On the jump-free null this estimator is undefined and returned rates near 50, so it needs a jump-free control before use. We think the strong confining drift pulling large jumps back within one lag may explain the residual bias, but this has not been tested.",body))
s.append(KeepTogether([Spacer(1,4),img(D+"fig4_jumps.png",W),
 Paragraph("<b>Figure 4.</b> (A) Steps with |whitened residual| &gt; 3 per time unit, median over 32 seeds (T = 1,000); the dotted line is the true S3 jump rate. (B) S3 at lag 0.02: fraction of true jumps flagged against false flags per time unit, one point per seed. (C) Moment estimate of the S3 jump rate per seed at lag 0.02, by record length; bars are medians. Compare Liu et al. Figs. 2C–D, 3D and 4C.",cap)]))


# ---------------- Part 2 ----------------
sm=pd.read_csv(M+"summary.csv").set_index(["system","map"])
S1="S1_double_well"
def f2(v,d=2):
    return "n/a" if v!=v else "0" if v==0 else (f"{v:.{d}f}" if abs(v)>=10**-d else f"{v:.3f}")
s.append(Paragraph("Part 2. Observation maps and PCA",h2))
s.append(Paragraph("Each map turns the latent path x(t) of Part 1 into an observed series y(t). One token is one saved step (0.02 time units). The Part 1 pipeline was rerun on y at a lag of one observed step (T = 1,000, 32 seeds), and each result is reported as the median ratio to the identity map on the same seed. For the lifts, a fixed random map takes x to 64 channels plus independent channel noise; PCA was fitted once per system on the pooled seeds, and PC1 was given the sign and SD of the latent.",body))
s.append(KeepTogether([table([["ID","Map","What it stands for"],
 ["B1, B6","Mean within one token; mean of 6-token blocks","A token that averages its epoch; coarser tokens"],
 ["W6, W20, W60","Moving mean over 6, 20, 60 tokens, stride 1","Overlapping context; W60 matches a 5-min context at a 5-s stride"],
 ["G05, G20, T05","Added Gaussian noise, SD 0.05 and 0.2; Student-t(3) noise, SD 0.05","Encoder or measurement noise, with and without heavy tails"],
 ["TANH1, TANH2, SINH","tanh(x), tanh(2x), sinh(x)","Monotone readout that saturates or expands"],
 ["PLIN","64-d linear lift, channel noise 0.5, PC1","Linear encoder"],
 ["PNL","64-d tanh-feature lift, channel noise 0.1, PC1","Nonlinear encoder"],
 ["PNUI03, PNUI2","PNL plus 64 channels driven by a fast OU process (relaxation 0.1), loading 0.3 and 2, PC1","Encoder that also carries a fast, unrelated signal"]],[30*mm,74*mm,W-104*mm]),Spacer(1,6)]))
s.append(Paragraph("Two coordinate-free quantities were added. The slowest implied timescale t<sub>2</sub> comes from a transition matrix on 20 quantile states, which is the primary endpoint in the schedule. The well-to-well switch rate counts crossings between the two well cores. Both are unchanged by any monotone map by construction.",body))

s.append(Paragraph("<b>Order-parameter trajectories.</b> The same S1 path keeps its two wells and its switch times under every map except strong nuisance (Figure 5). Averaging smooths the trace, noise thickens it and tanh(2x) flattens the wells against ±1. PC1 correlated with the latent at 0.997 for the linear lift and 0.995 for the tanh lift, with or without weak nuisance. With strong nuisance PC1 followed the nuisance process (correlation 0.011 with the latent), and the latent moved to PC2 (0.995).",body))
s.append(KeepTogether([Spacer(1,4),img(M+"fig5_map_trajectory.png",W*0.8),
 Paragraph("<b>Figure 5.</b> One S1 path (seed 5100, first 200 units) through six maps. Compare Figure 1 and Liu et al. Fig. 1B.",cap)]))

s.append(Paragraph("<b>Potential well and timescales.</b> At baseline t<sub>2</sub> was 15.95 at lag 2.4 and 17.03 at lag 6, against 17.60 from the generator. Under noise and under PC1 of the noisy lifts it stayed within 2% of baseline, except for the larger Gaussian noise (0.88). Strong nuisance is the exception among the lifts (0.04, discussed below). The 60-token window raised it by 18% at lag 2.4 and by 97% at lag 0.6, converging at longer lag (Figure 6C). The switch rate doubled under the larger noise (2.03) and fell to 0.84 under the 60-token window. For the fast systems N0 and S2 the estimate was accurate at lag 0.6 but 1.9 times too long at lag 6, so the estimator has a usable lag window that must be found by a lag sweep.",body))
s.append(Paragraph("The fitted barrier moved far more: from 0.009 times baseline (60-token window) to 8.8 times (larger noise). The ratio of barrier to d<sub>0</sub> has no units, yet it also moved, from 0.40 (60-token window) and 0.44 (tanh) to 1.52 (sinh) (Figure 6A). Under tanh(2x) it collapsed to 0.004, and 31% of seeds lost the double well in the drift fit.",body))
rows=[["Map","Barrier","d<sub>0</sub>","Barrier / d<sub>0</sub>","t<sub>2</sub> (lag 2.4)","Switch rate","d<sub>2</sub> &gt; 0 (% of seeds)","Flags"]]
LAB={"B1":"Token mean","B6":"6-token block","W6":"Window 6","W20":"Window 20","W60":"Window 60","G05":"Gaussian 0.05","G20":"Gaussian 0.2","T05":"t(3) 0.05","TANH1":"tanh(x)","TANH2":"tanh(2x)","SINH":"sinh(x)","PLIN":"PC1, linear lift","PNL":"PC1, tanh lift","PNUI03":"PC1, weak nuisance","PNUI2":"PC1, strong nuisance"}
for m,l in LAB.items():
    r=sm.loc[(S1,m)]
    rows.append([l,f2(r.barrier_ratio),f2(r.d0_ratio),f2(r.barrier_over_d0_ratio),f2(r.t2_lag24_ratio),f2(r.switches_ratio),f"{100*r.d2_positive:.0f}",f2(r.flag_rate_ratio)])
s.append(KeepTogether([Spacer(1,2),table(rows,[34*mm,17*mm,17*mm,22*mm,22*mm,20*mm,24*mm,W-156*mm]),
 Paragraph("<b>Table 1.</b> S1 double well, T = 1,000: median ratio to the identity map, paired by seed (d<sub>2</sub> column: share of seeds; truth is zero). Flags are per time unit; the 6-token block has six times fewer steps per unit.",cap)]))
s.append(KeepTogether([Spacer(1,2),img(M+"fig6_map_potential.png",W*0.9),
 Paragraph("<b>Figure 6.</b> S1 under each map. (A) Fitted barrier divided by d<sub>0</sub> per seed; dotted line is the truth. (B) Stationary potential -ln p of the standardised observed coordinate. (C) Implied timescale against transition-matrix lag; dotted line is the exact value 17.6. (D) Median ratio to baseline of the implied timescale, switch rate and fitted barrier. Compare Figure 2 and Liu et al. Figs. 2A and 3C.",cap)]))

s.append(Paragraph("<b>Diffusion geometry.</b> The apparent diffusion at the centre followed simple theory (Figure 7A). The token mean gave 0.67 (2/3 expected). Moving means over n tokens gave 0.173, 0.056 and 0.021 (1/n = 0.167, 0.050, 0.017). Added noise gave 2.01 and 16.97 (1 + σ<super>2</super>/(Dτ) = 2 and 17). The 60-token window therefore shrinks the apparent noise about 48-fold.",body))
s.append(Paragraph("The sign of d<sub>2</sub> depended on the readout (Figures 7B–C). Under tanh(x) and under PC1 of the tanh lift it was negative in 100% of seeds for every system, including S2, whose true d<sub>2</sub> is positive. Under sinh(x) it was positive in 100% of N0 and S1 seeds, whose true d<sub>2</sub> is zero. Heavy-tailed noise alone made it positive in 91% of N0 seeds, against 47% at baseline. This is expected: for y = g(x) the diffusion becomes D g'(x)<super>2</super>, so its shape belongs to the coordinate as much as to the dynamics. The preprint's 65.2% of nights with positive d<sub>2</sub> should be read with that in mind.",body))
s.append(Paragraph("Second-state calls failed in both directions (Figure 7D). Under tanh(2x) the stationary density of N0 and S2 showed two wells in 100% of seeds, although both have one; the drift fit did not show them (0%). With strong nuisance, neither the drift fit nor the density found the true double well of S1 in any seed, and t<sub>2</sub> fell to 0.04 of baseline. On N0 the F-test for state-dependent noise rejected in 22–31% of seeds under moving means, against 3% at baseline.",body))
s.append(KeepTogether([Spacer(1,4),img(M+"fig7_map_diffusion.png",W*0.9),
 Paragraph("<b>Figure 7.</b> (A) Fitted d<sub>0</sub> as a ratio to baseline, with theory where available. (B) Dimensionless curvature d<sub>2</sub>·SD<super>2</super>/d<sub>0</sub>, median over seeds. (C) Share of seeds with d<sub>2</sub> &gt; 0; the dotted line is the share of nights reported by Liu et al. (D) Share of seeds showing two wells or state-dependent noise, by criterion. Compare Figure 3 and Liu et al. Figs. 3A–B.",cap)]))

s.append(Paragraph("<b>Jumps.</b> On jump-free S1 the flag rate rose 15-fold under the 60-token window, 27-fold under tanh(x), 173-fold under tanh(2x) and 7-fold under PC1 of the tanh lift (Figure 8A). The excess sits where the fitted quadratic D is zero or negative, so the whitened residual is undefined or very large there. Under tanh(2x), 46% of steps were flagged and the fitted D was non-positive at 46% of samples; across seeds the two were correlated above 0.95 for every map with an excess. These flags therefore mark a failed diffusion fit, not jumps. In S3 the share of true jumps detected fell from 0.77 to 0.59 (token mean), 0.34 (larger noise), 0.21 (60-token window) and 0.003 (strong nuisance), while false flags per time unit rose from 0.074 to 2.8 (60-token window) and 18 (tanh(2x)) (Figure 8B).",body))
s.append(KeepTogether([Spacer(1,4),img(M+"fig8_map_jumps.png",W),
 Paragraph("<b>Figure 8.</b> (A) Flags per time unit on the three jump-free systems, median over seeds; dotted line is the Gaussian tail rate. (B) S3: share of true jumps flagged (left axis) and false flags per time unit (right axis, log); dotted line is the true jump rate on the right axis. The 6-token block has no hit rate because jump labels were not carried to block level. Compare Figure 4 and Liu et al. Figs. 2C–D.",cap)]))

# ---------------- Part 3 ----------------
ec=pd.read_csv(M+"encoder_check.csv"); tc=pd.read_csv(M+"trend_check.csv")
s.append(Paragraph("Part 3. Trend across noise levels and a trained encoder",h2))
s.append(Paragraph("Because one parameter set per system cannot show whether a trend is preserved, S1 was rerun with the noise D = 0.0833, 0.125 and 0.25. The drift is unchanged, so the true barrier is 0.25 throughout and barrier/D is 3, 2 and 1; the exact slowest timescales are 49.7, 17.6 and 5.3. Five maps were applied to the first 16 seeds (T = 1,000). Then a 1-D bottleneck autoencoder (layers of input size, 64, 1, 64 and input size, with tanh units, trained for about 8 epochs) was trained once on frames pooled across the three levels and frozen, from five initialisations. It was applied to the tanh lift of Part 2 and to the strong-nuisance lift, and compared with PC1 fitted on the same pooled frames. Sign and scale of each readout were fixed from the latent. Input was a single frame, not a context window.",body))
s.append(KeepTogether([Spacer(1,2),img(M+"fig9_encoder_structure.png",W*0.92),
 Paragraph("<b>Figure 9.</b> The autoencoder. The 1-unit bottleneck value is the one-dimensional coordinate analysed in Part 3. Training minimises the mean squared error between output and input, and uses no information about the latent. Frames were standardised per channel; Adam, learning rate 0.002, batch 1,024, 8 epochs; every 5th frame pooled over three noise levels and 16 seeds (480,000 frames); five initialisations; weights frozen afterwards.",cap)]))
s.append(Paragraph("<b>Maps.</b> Barrier/D fell with noise in the right order under all five maps, but its magnitude was off by up to a factor of five (tanh(x) at barrier/D = 1 gave 0.21). The raw barrier, flat in truth and at 0.23 under the identity map, fell with noise under tanh(x) (0.108 to 0.046 as noise rose), rose under sinh(x) (0.36 to 0.45), and fell by a factor of 2.4 under added noise. A trend in raw barrier across nights or groups could therefore come from the map alone. The timescale kept its order under every map, and it was identical under the monotone maps (Figures 10A–C).",body))
rows=[["Readout","Barrier/D (truth 3, 2, 1)","Timescale (exact 49.7, 17.6, 5.3)","d<sub>2</sub> (truth 0)"]]
def med3(df,col): return ", ".join(f"{df[df.D==D][col].median():.1f}" for D in [0.0833,0.125,0.25])
g=ec[(ec.lift=="PNL")]
pc=g[g.model=="PC1"]; ae=g[g.model.str.startswith("AE")]
pcd=pc.groupby("D").d2.median(); aed=ae.groupby(["model","D"]).d2.median()
rows.append(["PC1, tanh lift",med3(pc,"bod"),med3(pc,"t2"),f"{pcd.min():.2f} to {pcd.max():.2f}"])
rng=lambda col,D: (ae[ae.D==D].groupby("model")[col].median().min(), ae[ae.D==D].groupby("model")[col].median().max())
rows.append(["Autoencoder, tanh lift, 5 initialisations","; ".join(f"{rng('bod',D)[0]:.1f}–{rng('bod',D)[1]:.1f}" for D in [0.0833,0.125,0.25]),
   med3(ae,"t2")+" (spread under 0.5%)", f"{aed.min():.2f} to {aed.max():.2f}"])
s.append(KeepTogether([Spacer(1,2),table(rows,[40*mm,42*mm,44*mm,W-126*mm]),
 Paragraph("<b>Table 2.</b> S1 under PC1 and a trained autoencoder, tanh lift. Median over 16 seeds; the autoencoder row gives the range of medians across initialisations. Values in the order D = 0.0833, 0.125, 0.25.",cap)]))
s.append(Paragraph("<b>Trained encoder, tanh lift.</b> The autoencoder tracked the latent closely (correlation 0.998). Its barrier/D was about 6.2, 3.8 and 1.8, roughly twice the truth, with ±7% spread across initialisations, whereas PC1 gave 2.9, 1.7 and 0.7. The timescale was the same for PC1 and for all five initialisations (35.1, 15.7 and 5.2 against exact 49.7, 17.6 and 5.3). The raw barrier fell from 0.71 to 0.51 as noise rose, although the true value is constant. The sign of d<sub>2</sub> was positive for the autoencoder and negative for PC1, with a truth of zero, so the reading of d<sub>2</sub> depends on the encoder even when both follow the latent.",body))
s.append(Paragraph("<b>Trained encoder, strong nuisance.</b> No readout found a double well. PC1 and one initialisation followed the nuisance (timescale 0.66, correlation with the latent 0.01). The other four correlated with the latent at 0.03 to 0.31, and their timescales were 16.7, 11.3, 16.0 and 11.4 at D = 0.0833 against an exact 49.7, with d<sub>2</sub> between +2.3 and +5.2. The order across noise levels held for all four, but the values differ between initialisations by a factor of up to 1.5 (Figure 10D). The autoencoder minimises reconstruction error, so a large fast signal can take the bottleneck, as it did for PC1.",body))
s.append(KeepTogether([Spacer(1,4),img(M+"fig10_trend_encoder.png",W*0.95),
 Paragraph("<b>Figure 10.</b> (A–C) S1 at three true noise levels, plotted against the true barrier/D. Lines: five maps, PC1 of the tanh lift, and the five autoencoder initialisations (thin red lines). (A) Fitted barrier/d<sub>0</sub>; the dotted line is the truth. (B) Implied timescale; the autoencoder and PC1 lines overlap. (C) Raw barrier; the true value is 0.25 at every level. (D) Strong-nuisance lift: timescale by readout, with exact values in the legend. Compare Liu et al. Fig. 3C–D, which compares length-matched nights.",cap)]))

s.append(Paragraph("Implications for embedding-based fits",h2))
s.append(Paragraph("Under direct observation, every quantity that has been given a clinical reading has a measurable bias: barrier height, the noise coefficients and jump counts. That bias depends on the ratio of lag to relaxation time and on record length. At a 5-s step, an 8-hour night has 5,760 steps, so Gaussian noise alone would produce about 15 threshold flags per night.",body))
s.append(Paragraph("A trained autoencoder led to the same picture: order across noise levels and the timescale were preserved, while the barrier, its trend and the sign of d<sub>2</sub> depended on the encoder. Once an observation map is added, the KM coefficients describe the observed coordinate, not the latent process. Context averaging, noise and a monotone readout each moved the barrier, d<sub>0</sub> and the sign of d<sub>2</sub> by large factors with the dynamics fixed. The implied timescale and the switch rate were far more stable, but they also have limits: heavy context averaging at short lag, strong noise, and a PC1 that is not the slow coordinate. In the strong-nuisance case the leading component by variance was the wrong one, and the latent sat in PC2.",body))
s.append(Paragraph("Not yet run",h2))
s.append(Paragraph("A linear autoencoder; a context window as encoder input; encoders trained on a different noise range from the one tested; a second system for the trend check; the token-mean map on N0 (its exact update has no within-token path); hit rate for the 6-token block; maps at shorter records than T = 1,000; all four ingredients combined in one system. Maps were applied one at a time, and the lift uses one fixed random encoder (seed 7000), so results for the lift are for that single draw. The trend and encoder checks use 16 seeds and one system, and the encoder output was scaled with the latent, which a real encoder does not allow.",body))
s.append(Paragraph("Next steps",h2))
s.append(Paragraph("Add a slowness penalty to the autoencoder and test whether it recovers the latent in the strong-nuisance case, then repeat the trend check on a second system. After that, use a public sleep encoder driven by a synthetic recording whose band power follows the latent. Compose maps in the order an encoder would apply them (lift, context window, PCA). Then move to the slowly driven fold and the replicated null panel in the schedule.",body))
s.append(Paragraph("Reproducibility",h2))
s.append(Paragraph("diffusion-suite/run_suite.py regenerates the Part 1 paths from seeds 5100–5131 and writes per-seed, per-bin and summary tables in about four minutes on two cores; make_liu_figs.py draws Figures 1–4. observation-maps/run_maps.py regenerates the same paths, applies the maps (noise streams PCG64(seed + 10000), lift noise PCG64(seed + 20000), lift weights seed 7000) and writes its tables in about six minutes; make_map_figs.py draws Figures 5–8. trend_check.py and encoder_check.py (about 15 min, needs torch) write the Part 3 tables, and make_trend_fig.py and make_encoder_diagram.py draw Figures 9 and 10. Parameters, package versions and checks are in each config.json. Level-1-combined-summary.csv holds the medians from steps 0, 0b and 0c in one table. Lags, lengths and maps reuse the same paths, so they are not independent confirmations.",body))

def deco(c,d):
    c.saveState(); c.setFont("NS",7.5); c.setFillColor(MUT)
    c.drawString(18*mm,10*mm,"Research update · KM calibration, steps 0 to 0d · 6 December 2026"); c.drawRightString(A4[0]-18*mm,10*mm,str(d.page)); c.restoreState()
doc=SimpleDocTemplate(P+"Research-update-note.pdf",pagesize=A4,leftMargin=18*mm,rightMargin=18*mm,topMargin=16*mm,bottomMargin=18*mm,
    title="Research update: calibrating Kramers–Moyal inference under direct observation, observation maps, PCA and a trained encoder",author="Perplexity Computer")
doc.build(s,onFirstPage=deco,onLaterPages=deco)
