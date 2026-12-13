"""GTAP 6.2's calibration: every market price 1, so every base quantity is a
HAR value at market prices and every parameter a value share (design,
"Normalisation and calibration").

Values are multiplied by ``SCALE`` (1e-6): the HAR's millions of USD become
trillions, so the largest levels are about 10 and IPOPT's absolute tolerance
means the same on every dataset. Percent changes do not depend on it; value
results (EV, DTBAL, the CNT decomposition) are divided by it back.

Five ``CESTree`` instances carry the nests, with flattened compound sets
(Decision 4A):

- firms: owner ``j.r`` (PROD x REG), nodes ``out`` (effective output
  ``QO/AO`` at price ``PS*AO``), ``va``, the endowments and one composite per
  traded good; leaves ``i.dom``/``i.imp`` (set HLEAF), the agent's sources;
- households: owner ``r`` (owner first, the CDE reads ``(r, i)``), one
  composite per good over the HLEAF leaves;
- government: owner ``r``, a Cobb-Douglas ``gov`` top over the composites;
- imports: owner ``i.s``, one node ``imp`` over the source regions (leaves
  REG), shifter ``AMS``;
- sluggish endowments: owner ``e.r``, one node ``tot`` over the producing
  sectors (leaves PROD), sigma = ETRAE < 0 (the CET, Decision 6a).

A CES weight is ``alpha = (q/Q) (p/P)^sigma`` from the base quantities and
prices of child and parent, so the dual price rows hold exactly at base; the
float32 noise of the HAR sits in the market and income rows, and the
``check`` period absorbs it.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from equilibria.templates.gtap6.data import Gtap6Data

SCALE = 1e-6
OUT, VA, GOV, IMP, TOT = "out", "va", "gov", "imp", "tot"


def leaf(good: str, src: str) -> str:
    return f"{good}.{src}"


def pair(a: str, b: str) -> str:
    return f"{a}.{b}"


def _div(num: np.ndarray, den: np.ndarray, default: float = 0.0) -> np.ndarray:
    num, den = np.broadcast_arrays(np.asarray(num, float), np.asarray(den, float))
    out = np.full(num.shape, default, dtype=float)
    np.divide(num, den, out=out, where=den != 0)
    return out


@dataclass
class Calibration:
    data: Gtap6Data
    sets: dict[str, tuple[str, ...]]
    values: dict[str, Any]
    base: dict[str, Any] = field(default_factory=dict)
    raw: dict[str, Any] = field(default_factory=dict)  # scaled data, by name


def calibrate(data: Gtap6Data) -> Calibration:
    d = data
    reg, trad, marg, endw, prod = d.reg, d.trad, d.marg, d.endw, d.prod
    endws, nsav = d.endws, d.nsav
    nr, nt, ne, npd = len(reg), len(trad), len(endw), len(prod)
    nm = len(marg)
    mi = [trad.index(m) for m in marg]
    s = SCALE
    vdfm, vifm, vdfa, vifa = d.vdfm * s, d.vifm * s, d.vdfa * s, d.vifa * s
    vfm, evfa, evoa = d.vfm * s, d.evfa * s, d.evoa * s
    vdpm, vipm, vdpa, vipa = d.vdpm * s, d.vipm * s, d.vdpa * s, d.vipa * s
    vdgm, vigm, vdga, viga = d.vdgm * s, d.vigm * s, d.vdga * s, d.viga * s
    vims, vxwd, vxmd = d.vims * s, d.vxwd * s, d.vxmd * s
    vst, vtwr = d.vst * s, d.vtwr * s
    save, vkb, vdep = d.save * s, d.vkb * s, d.vdep * s

    # derived coefficients (the TABLO's formulas)
    vfa_t = vdfa + vifa  # (T, P, R)
    vva = evfa.sum(axis=0)  # (P, R)
    voa_p = vva + vfa_t.sum(axis=0)  # (P, R)
    vdm = vdpm + vdgm + vdfm.sum(axis=1)  # (T, R)
    vom_t = vdm + vxmd.sum(axis=2)
    vom_t[mi] += vst
    vom_e = vfm.sum(axis=1)  # (E, R)
    vom_c = voa_p[nt]  # (R,) cgds: VOM = VOA
    vpa, vga = vdpa + vipa, vdga + viga  # (T, R)
    privexp, govexp = vpa.sum(axis=0), vga.sum(axis=0)
    income = privexp + govexp + save
    vtfsd = vtwr.sum(axis=0)  # (T, R, R)

    # ---- prices and powers at base
    ps0_p = _div(voa_p, np.concatenate([vom_t, vom_c[None]]), 1.0)  # (P, R)
    ps0_e = _div(evoa, vom_e, 1.0)  # (E, R)
    pfd0, pfm0 = _div(vdfa, vdfm, 1.0), _div(vifa, vifm, 1.0)
    pfe0 = _div(evfa, vfm, 1.0)
    ppd0, ppm0 = _div(vdpa, vdpm, 1.0), _div(vipa, vipm, 1.0)
    pgd0, pgm0 = _div(vdga, vdgm, 1.0), _div(viga, vigm, 1.0)
    pfob0 = _div(vxwd, vxmd, 1.0)
    tau = _div(vtwr, vxmd[None], 0.0)  # (M, T, R, R)
    pcif0 = np.where(vxmd > 0, pfob0 + tau.sum(axis=0), 1.0)
    pms0 = _div(vims, vxmd, 1.0)
    txs0 = 1.0 / pfob0
    tms0 = pms0 / pcif0

    # ---- sets
    fown = tuple(pair(j, r) for j in prod for r in reg)
    fnode = (OUT, VA, *endw, *trad)
    hleaf = tuple(leaf(i, src) for i in trad for src in ("dom", "imp"))
    gnode = (GOV, *trad)
    impo = tuple(pair(i, r) for i in trad for r in reg)
    eown = tuple(pair(e, r) for e in endws for r in reg)
    for names in (fnode, gnode):
        if len(set(names)) != len(names):
            raise ValueError(f"{d.dataset}: a good or endowment is named like a node")
    no = len(fown)
    nfn = len(fnode)
    fi = {n: k for k, n in enumerate(fnode)}

    def fo(j: int, r: int) -> int:
        return j * nr + r

    # ---- firm tree
    alpha_f = np.zeros((nfn, nfn, no))
    sigma_f = np.zeros((nfn, no))
    leaf_f = np.zeros((2 * nt, nfn, no))
    qft = np.zeros((nfn, no))
    pft = np.ones((nfn, no))
    qfs = np.zeros((2 * nt, no))
    pfs = np.ones((2 * nt, no))
    vom_p = np.concatenate([vom_t, vom_c[None]])  # (P, R)
    for j in range(npd):
        for r in range(nr):
            o = fo(j, r)
            st, sva = d.esubt[j], d.esubva[j]
            sigma_f[fi[OUT], o], sigma_f[fi[VA], o] = st, sva
            q_out, p_out = vom_p[j, r], ps0_p[j, r]
            qft[fi[OUT], o], pft[fi[OUT], o] = q_out, p_out
            qft[fi[VA], o] = vva[j, r]
            if q_out > 0:
                alpha_f[fi[VA], fi[OUT], o] = vva[j, r] / q_out * p_out**-st
            for e_k, e in enumerate(endw):
                q = vfm[e_k, j, r]
                qft[fi[e], o], pft[fi[e], o] = q, pfe0[e_k, j, r]
                if q > 0 and vva[j, r] > 0:
                    alpha_f[fi[e], fi[VA], o] = q / vva[j, r] * pfe0[e_k, j, r] ** sva
            for i_k, i in enumerate(trad):
                q = vfa_t[i_k, j, r]
                sd = d.esubd[i_k]
                sigma_f[fi[i], o] = sd
                qft[fi[i], o] = q
                if q > 0 and q_out > 0:
                    alpha_f[fi[i], fi[OUT], o] = q / q_out * p_out**-st
                for src_k, (qm, pm) in enumerate(
                    ((vdfm, pfd0), (vifm, pfm0))
                ):  # dom, imp
                    lk = 2 * i_k + src_k
                    qfs[lk, o], pfs[lk, o] = qm[i_k, j, r], pm[i_k, j, r]
                    if qm[i_k, j, r] > 0:
                        leaf_f[lk, fi[i], o] = qm[i_k, j, r] / q * pm[i_k, j, r] ** sd

    # ---- household tree (owner first: (r, child, parent))
    alpha_h = np.zeros((nr, nt, nt))
    sigma_h = np.tile(d.esubd, (nr, 1))
    leaf_h = np.zeros((nr, 2 * nt, nt))
    qps = np.zeros((2 * nt, nr))
    pps = np.ones((2 * nt, nr))
    # ---- government tree ((child, parent, r))
    ng = len(gnode)
    alpha_g = np.zeros((ng, ng, nr))
    sigma_g = np.zeros((ng, nr))
    sigma_g[0] = 1.0
    leaf_g = np.zeros((2 * nt, ng, nr))
    qgt = np.zeros((ng, nr))
    qgt[0] = govexp
    qgs = np.zeros((2 * nt, nr))
    pgs = np.ones((2 * nt, nr))
    for i_k in range(nt):
        sd = d.esubd[i_k]
        sigma_g[1 + i_k] = sd
        qgt[1 + i_k] = vga[i_k]
        alpha_g[1 + i_k, 0] = _div(vga[i_k], govexp)
        for src_k, (qh, ph, qg, pg) in enumerate(
            ((vdpm, ppd0, vdgm, pgd0), (vipm, ppm0, vigm, pgm0))
        ):
            lk = 2 * i_k + src_k
            qps[lk], pps[lk] = qh[i_k], ph[i_k]
            qgs[lk], pgs[lk] = qg[i_k], pg[i_k]
            leaf_h[:, lk, i_k] = _div(qh[i_k], vpa[i_k]) * ph[i_k] ** sd
            leaf_g[lk, 1 + i_k] = _div(qg[i_k], vga[i_k]) * pg[i_k] ** sd

    # ---- import tree: owner i.s, node imp, leaves r (source)
    qim0 = vims.sum(axis=1)  # (T, S): cost side
    leaf_m = np.zeros((nr, 1, nt * nr))
    sigma_m = np.zeros((1, nt * nr))
    qxs = np.zeros((nr, nt * nr))
    pms = np.ones((nr, nt * nr))
    for i_k in range(nt):
        for s_k in range(nr):
            o = i_k * nr + s_k
            sm = d.esubm[i_k]
            sigma_m[0, o] = sm
            qxs[:, o] = vxmd[i_k, :, s_k]
            pms[:, o] = pms0[i_k, :, s_k]
            leaf_m[:, 0, o] = (
                _div(vxmd[i_k, :, s_k], qim0[i_k, s_k]) * pms0[i_k, :, s_k] ** sm
            )

    # ---- sluggish endowments: owner e.r, node tot, leaves PROD
    nes = len(endws)
    leaf_c = np.zeros((npd, 1, nes * nr))
    sigma_c = np.zeros((1, nes * nr))
    qoes = np.zeros((npd, nes * nr))
    for k, e in enumerate(endws):
        e_k = endw.index(e)
        for r in range(nr):
            o = k * nr + r
            sigma_c[0, o] = d.etrae[e_k]
            qoes[:, o] = vfm[e_k, :, r]
            leaf_c[:, 0, o] = _div(vfm[e_k, :, r], vom_e[e_k, r])

    # ---- margins
    vtmprov = vst.sum(axis=1)  # (M,)
    theta_t = _div(vst, vtmprov[:, None])  # (M, R)

    # ---- regional household
    conshr = _div(vpa, privexp)  # (T, R)
    eta0 = (conshr * d.incpar).sum(axis=0)
    xp, xg, xs = privexp / income, govexp / income, save / income
    b_p, b_g, b_s = eta0 * xp, xg, xs
    bsum = b_p + b_g + b_s
    dpar = np.stack([d.dparsum * b_p / bsum, d.dparsum * b_g / bsum,
                     d.dparsum * b_s / bsum])  # fmt: skip
    # CDE: alpha = B_i = z_i E^b_i, z = (s/b)/sum(s/b), E = PRIVEXP/POP
    sb = _div(conshr, d.subpar)
    z = sb / sb.sum(axis=0)
    cde_alpha = (z * privexp**d.subpar).T  # (R, T)

    # ---- taxes at base (value, by region)
    taxes = {
        "TPC": (vdpa - vdpm + vipa - vipm).sum(axis=0),
        "TGC": (vdga - vdgm + viga - vigm).sum(axis=0),
        "TIU": (vdfa - vdfm + vifa - vifm).sum(axis=(0, 1)),
        "TFU": (evfa - vfm).sum(axis=(0, 1)),
        "TOUT": (vom_p - voa_p).sum(axis=0),
        "TEX": (vxwd - vxmd).sum(axis=(0, 2)),
        "TIM": (vims - vxwd - vtfsd).sum(axis=(0, 1)),
        "TINC": (vom_e - evoa).sum(axis=0),
    }
    cap = endw.index(d.endwc[0])
    fy0 = vom_e.sum(axis=0) - vdep
    delta = vdep / vkb
    reginv = vom_c
    ke0 = (1 - delta) * vkb + reginv
    rorc0 = evoa[cap] / vkb - delta

    # ---- every NSAV level
    pm = np.ones((len(nsav), nr))
    qo = np.concatenate([vom_e, vom_t, vom_c[None]])
    ps = np.concatenate([ps0_e, ps0_p])
    to0 = ps / pm

    sets = {
        "REG": reg, "TRAD": trad, "MARG": marg, "ENDW": endw, "ENDWS": endws,
        "PROD": prod, "NSAV": nsav, "FOWN": fown, "FNODE": fnode,
        "HLEAF": hleaf, "GNODE": gnode, "IMPO": impo, "INODE": (IMP,),
        "EOWN": eown, "CNODE": (TOT,),
    }  # fmt: skip
    values: dict[str, Any] = {
        "alpha_f": alpha_f, "sigma_f": sigma_f, "leaf_f": leaf_f,
        "alpha_h": alpha_h, "sigma_h": sigma_h, "leaf_h": leaf_h,
        "alpha_g": alpha_g, "sigma_g": sigma_g, "leaf_g": leaf_g,
        "alpha_m": np.zeros((1, 1, nt * nr)), "sigma_m": sigma_m, "leaf_m": leaf_m,
        "alpha_c": np.zeros((1, 1, nes * nr)), "sigma_c": sigma_c, "leaf_c": leaf_c,
        "one_hleaf": np.ones(2 * nt), "one_reg": np.ones(nr),
        "one_prod": np.ones(npd),
        "tfd0": pfd0, "tfm0": pfm0, "tf0": pfe0, "tpd0": ppd0, "tpm0": ppm0,
        "tgd0": pgd0, "tgm0": pgm0, "tau": tau, "theta_t": theta_t,
        "cde_cells": (vpa.T > 0).astype(float), "cde_alpha": cde_alpha,
        "cde_b": d.subpar.T.copy(), "cde_e": d.incpar.T.copy(),
        "incpar": d.incpar.copy(),
        "b_p": b_p, "b_g": b_g, "b_s": b_s, "dpar": dpar,
        "govexp0": govexp, "qsave0": save, "kbratio": vkb / vom_e[cap],
        "delta": delta, "ke_kb0": ke0 / vkb, "rore0": rorc0, "ni0": reginv - vdep,
        "rorflex": d.rorflex.copy(),
    }  # fmt: skip
    ones = {
        k: np.ones(shape)
        for k, shape in {
            "TP": nr, "POP": nr, "AU": nr, "DPPRIV": nr, "DPGOV": nr, "DPSAVE": nr,
            "INCOMESLACK": nr, "PSAVESLACK": nr, "CGDSLACK": nr, "PSAVE": nr,
            "UG": nr, "U": nr, "UP": nr, "PCGDS": nr, "RORG": (),
            "PFACTWLD": (), "TX": (nt, nr), "TM": (nt, nr), "PIMT": (1, nt * nr),
            "TRADSLACK": (nt, nr), "ENDWSLACK": (ne, nr), "PFACTREAL": (ne, nr),
            "PPRIV": nr, "PT": nm, "ATM": nt, "ATF": nt, "ATS": nr, "ATD": nr,
            "AOSEC": npd, "AOREG": nr, "AOALL": (npd, nr), "AVASEC": npd,
            "AVAREG": nr, "AFCOM": nt, "AFSEC": npd, "AFREG": nr,
            "AFALL": (nt, npd, nr), "AFECOM": ne, "AFESEC": npd, "AFEREG": nr,
            "AFEALL": (ne, npd, nr), "PROFITSLACK": (npd, nr),
            "LAMF": (nfn, no), "AMS": (nr, 1, nt * nr), "ATMFSD": (nm, nt, nr, nr),
            "PET": (1, nes * nr), "PMES": (npd, nes * nr), "PPT": (nr, nt),
            "PGT": (ng, nr), "PTRANS": (nt, nr, nr),
        }.items()
    }  # fmt: skip
    base: dict[str, Any] = {
        **ones,
        "PM": pm, "QO": qo, "PS": ps, "TO": to0,
        "QFT": qft, "PFT": pft, "QFS": qfs, "PFS": pfs,
        "QPT": vpa.T.copy(), "QPS": qps, "PPS": pps,
        "QGT": qgt, "QGS": qgs, "PGS": pgs,
        "QIMT": qim0.reshape(1, nt * nr), "QXS": qxs, "PMS": pms,
        "QET": vom_e[[endw.index(e) for e in endws]].reshape(1, nes * nr),
        "QOES": qoes, "QDS": vdm,
        "PFOB": pfob0, "PCIF": pcif0, "TXS": txs0, "TMS": tms0,
        "QTMFSD": vtwr.copy(), "QTM": vtwr.sum(axis=(1, 2, 3)), "QST": vst.copy(),
        "Y": income, "FY": fy0, "YP": privexp, "YG": govexp, "SAVE": save,
        "QSAVE": save.copy(), "ETA": eta0, **taxes,
        "KB": vkb.copy(), "KE": ke0, "KSVCES": vom_e[cap].copy(),
        "RENTAL": ps0_e[cap].copy(), "QCGDS": reginv.copy(), "RORC": rorc0,
        "RORE": rorc0.copy(), "GCGDS": np.ones(()),
        # CDE (shared block's variables)
        "CONSHR": conshr.T.copy(), "CDEMM": privexp.copy(),
    }  # fmt: skip
    raw = {
        "vfa_t": vfa_t, "vva": vva, "voa_p": voa_p, "vom_p": vom_p,
        "vom_e": vom_e, "income": income, "privexp": privexp, "govexp": govexp,
        "vpa": vpa, "vga": vga, "vims": vims, "vxwd": vxwd, "vxmd": vxmd,
        "vtwr": vtwr, "vst": vst, "save": save, "vkb": vkb, "vdep": vdep,
        "vfm": vfm, "evfa": evfa, "evoa": evoa, "rordelta": d.rordelta,
    }  # fmt: skip
    return Calibration(data=d, sets=sets, values=values, base=base, raw=raw)
