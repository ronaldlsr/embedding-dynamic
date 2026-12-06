"""Cheap per-record diagnostics of the readouts (evaluation records, non-CONST):
lag-1 and lag-60 autocorrelation, correlation with embedding norm (all / BAS dims 0-127 / EMG dims 384-511),
oracle correlation with x and with the centred 60-token (5-min) moving mean of x.
Writes results/readout_diagnostics.csv. Composed NOSHARED: readout correlation with the EMG path x_emg in
results/noshared_xemg.csv."""
import numpy as np, pandas as pd, os
m = pd.read_csv('/home/user/workspace/projects/sleepdynamics-X0qYC_j0QzSM7h_4Q5eg8g/files/paper-2/level2/manifest.csv')
ev = m[(m.record.str[-2:].astype(int) <= 7) & (m.group != 'CONST')]
def ac(v, k=1):
    g = np.isfinite(v[:-k]) & np.isfinite(v[k:]); return np.corrcoef(v[:-k][g], v[k:][g])[0, 1]
def c(a, b):
    g = np.isfinite(a) & np.isfinite(b); return np.corrcoef(a[g], b[g])[0, 1]
rows = []
for rec, grp in zip(ev.record, ev.group):
    R = np.load(f'/tmp/l2/readouts/{rec}.npz'); E = np.load(f'/tmp/l2/emb/{rec}.npz')['centre'].astype(np.float32)
    nrm = np.linalg.norm(E, axis=1); bas = np.linalg.norm(E[:, :128], axis=1); emg = np.linalg.norm(E[:, 384:], axis=1)
    x = R['x']; xf = R['x_full']
    xs = pd.Series(xf).rolling(60, center=True, min_periods=60).mean().values
    r = dict(record=rec, group=grp, ac1_x=ac(x), ac60_x=ac(x, 60))
    for n in ['pc1_syn', 'pc1_syn_rc', 'pc1_real', 'pc1_real_nc', 'oracle', 'psi_syn_rc']:
        v = R[n]; r[f'ac1_{n}'] = ac(v); r[f'ac60_{n}'] = ac(v, 60)
        r[f'norm_{n}'] = c(v, nrm); r[f'bas_{n}'] = c(v, bas); r[f'emg_{n}'] = c(v, emg)
    r['oracle_x'] = c(R['oracle'], x); r['oracle_xs60'] = c(R['oracle'], xs)
    rows.append(r)
d = pd.DataFrame(rows); d.to_csv('results/readout_diagnostics.csv', index=False)
pd.set_option('display.width', 250); pd.set_option('display.max_columns', 60)
print(d.drop(columns=['record', 'group']).median().round(3).to_string())
print(d.groupby('group')[['ac1_x', 'oracle_x', 'oracle_xs60', 'ac1_oracle']].median().round(3))
ns = []
for i in range(8):
    rec = f'NOSHARED_{i:02d}'
    R = np.load(f'/tmp/l2/readouts/{rec}.npz'); xe = np.load(f'/tmp/l2/emb/{rec}.npz')['x_emg'].astype(float)
    row = dict(record=rec, r_xbas_xemg=c(R['x'], xe))
    for n in ['oracle', 'oracle_bas', 'oracle_emg', 'psi_syn_rc', 'psi_real_nc']:
        row[f'{n}_vs_xbas'] = c(R[n], R['x']); row[f'{n}_vs_xemg'] = c(R[n], xe)
    ns.append(row)
ns = pd.DataFrame(ns); ns.to_csv('results/noshared_xemg.csv', index=False)
print(ns.drop(columns='record').median().round(3).to_string())
