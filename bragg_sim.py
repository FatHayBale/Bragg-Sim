#!/usr/bin/env python3
"""
Usage:  python bragg_sim.py [config.yaml]
Requires: numpy, matplotlib, pyyaml
"""
import sys
import time
from pathlib import Path

import numpy as np
import yaml

M_E = 0.51099895  # electron mass (MeV/c^2)
K_BETHE = 0.307075  # 4*pi*N_A*r_e^2*m_e*c^2 (MeV cm^2 / mol)


def load_config(path):
    with open(path, "r") as f:
        return yaml.safe_load(f)


def kinematics(E, mass):
    gamma = 1.0 + E / mass
    beta2 = 1.0 - 1.0 / (gamma * gamma)
    return beta2, gamma


def stopping_power(E, beam, medium):
    """Bethe-Bloch electronic stopping power in MeV/cm."""
    mass = beam["mass_MeV"]
    z = beam["charge"]
    I_MeV = medium["mean_excitation_eV"] * 1e-6

    beta2, gamma = kinematics(E, mass)
    bg2 = gamma * gamma - 1.0
    ratio = M_E / mass
    t_max = 2.0 * M_E * bg2 / (1.0 + 2.0 * gamma * ratio + ratio * ratio)

    log_term = 0.5 * np.log(2.0 * M_E * bg2 * t_max / (I_MeV * I_MeV)) - beta2
    prefactor = K_BETHE * (z * z) * medium["Z_over_A"] * medium["density_g_cm3"] / beta2
    return np.maximum(prefactor * log_term, 1e-6)


def bohr_sigma(ds, E, beam, medium):
    """Bohr energy straggling standard deviation (MeV)."""
    beta2, _ = kinematics(E, beam["mass_MeV"])
    var = (
        0.157
        * medium["Z_over_A"]
        * medium["density_g_cm3"]
        * ds
        * (1.0 - 0.5 * beta2)
        / (1.0 - beta2)
    )
    return np.sqrt(var) * abs(beam["charge"])


def highland_sigma(ds, E, beam, medium, log_corr=False):
    """Planar RMS scattering angle from Highland's formula (rad)."""
    mass = beam["mass_MeV"]
    z = beam["charge"]
    X0 = medium["radiation_length_cm"]

    beta2, _ = kinematics(E, mass)
    pc = np.sqrt(E * E + 2.0 * E * mass)
    pv = pc * np.sqrt(beta2)
    theta0 = (13.6 / pv) * abs(z) * np.sqrt(ds / X0)

    if log_corr:
        x_ratio = np.maximum(ds * (z * z) / (X0 * beta2), 1e-12)
        theta0 *= np.maximum(1.0 + 0.038 * np.log(x_ratio), 0.3)
    return theta0


def simulate(cfg, rng):
    beam = cfg["beam"]
    medium = cfg["medium"]
    tr = cfg["transport"]
    grid_cfg = cfg["grid"]

    n_part = int(beam["n_particles"])
    dz = grid_cfg["dz_cm"]
    dx = grid_cfg["dx_cm"]
    z_max = grid_cfg["z_max_cm"]
    x_half = grid_cfg["x_half_width_cm"]

    nz = int(round(z_max / dz))
    nx = int(round(2.0 * x_half / dx))
    edep = np.zeros(nx * nz, dtype=np.float64)

    E0 = beam["particle_energy_MeV"]
    cutoff = tr["low_energy_cutoff_MeV"]
    E = rng.normal(E0, E0 * beam["energy_spread_percent"] / 100.0, n_part)
    E = np.maximum(E, cutoff + 1e-3)
    E_init = float(E.sum())

    x = rng.normal(0.0, beam["lateral_sigma_cm"], n_part)
    z = np.zeros(n_part)
    ang_sigma = beam.get("angular_sigma_rad", 0.0)
    theta = rng.normal(0.0, ang_sigma, n_part) if ang_sigma > 0 else np.zeros(n_part)

    escaped = 0.0
    outside_grid = 0.0
    nuclear_stops = 0
    steps = 0

    def deposit(xp, zp, weights):
        nonlocal outside_grid
        iz = np.floor(zp / dz).astype(np.int64)
        ix = np.floor((xp + x_half) / dx).astype(np.int64)
        inside = (iz >= 0) & (iz < nz) & (ix >= 0) & (ix < nx)
        if inside.any():
            flat_idx = ix[inside] * nz + iz[inside]
            edep[:] += np.bincount(flat_idx, weights=weights[inside], minlength=nx * nz)
        if (~inside).any():
            outside_grid += float(weights[~inside].sum())

    max_steps = tr.get("max_steps", 200000)
    adaptive = tr.get("adaptive_step", True)
    use_straggling = tr.get("straggling", True)
    use_scattering = tr.get("scattering", True)
    log_corr = tr.get("highland_log_correction", False)
    nuc_rate = tr.get("nuclear_loss_per_cm", 0.0)

    while E.size > 0 and steps < max_steps:
        steps += 1
        S = stopping_power(E, beam, medium)
        ds = np.full(E.size, tr["step_cm"])
        if adaptive:
            ds_adapt = np.maximum(tr["max_energy_loss_fraction"] * E / S, tr["min_step_cm"])
            ds = np.minimum(ds, ds_adapt)

        dE = S * ds
        if use_straggling:
            dE = rng.normal(dE, bohr_sigma(ds, E, beam, medium))
        dE = np.clip(dE, 0.0, E)

        if use_scattering:
            sigma_th = highland_sigma(ds, E, beam, medium, log_corr=log_corr)
            theta = theta + rng.normal(0.0, 1.0, E.size) * sigma_th

        x_next = x + ds * np.sin(theta)
        z_next = z + ds * np.cos(theta)
        deposit(0.5 * (x + x_next), 0.5 * (z + z_next), dE)
        E_next = E - dE

        left_box = (z_next < 0.0) | (z_next >= z_max) | (np.abs(x_next) >= x_half)

        if nuc_rate > 0.0:
            nuc_hit = rng.random(E.size) < (nuc_rate * ds)
            nuclear_stops += int((nuc_hit & ~left_box).sum())
        else:
            nuc_hit = np.zeros(E.size, dtype=bool)

        stopped = (E_next <= cutoff) | nuc_hit
        deposit_local = stopped & ~left_box
        if deposit_local.any():
            deposit(x_next[deposit_local], z_next[deposit_local], E_next[deposit_local])

        if left_box.any():
            escaped += float(E_next[left_box].sum())

        alive = ~(stopped | left_box)
        E = E_next[alive]
        x = x_next[alive]
        z = z_next[alive]
        theta = theta[alive]

    if E.size > 0:
        print(f"Warning: {E.size} particles still active after {max_steps} steps")

    edep_2d = edep.reshape(nx, nz)
    stats = {
        "steps": steps,
        "E_init": E_init,
        "E_deposited": float(edep_2d.sum()),
        "escaped": escaped,
        "outside_grid": outside_grid,
        "nuclear_stops": nuclear_stops,
    }
    return edep_2d, stats


def analyze(edep, cfg):
    dz = cfg["grid"]["dz_cm"]
    depth = (np.arange(edep.shape[1]) + 0.5) * dz
    curve = edep.sum(axis=0) / dz

    i_peak = int(np.argmax(curve))
    peak_val = curve[i_peak]

    def distal_range(fraction):
        target = fraction * peak_val
        for i in range(i_peak, len(curve) - 1):
            if curve[i] >= target > curve[i + 1]:
                frac = (curve[i] - target) / (curve[i] - curve[i + 1])
                return depth[i] + frac * dz
        return float("nan")

    entrance_mask = depth <= max(0.1 * depth[i_peak], dz)
    entrance = curve[entrance_mask].mean()

    return {
        "depth": depth,
        "curve": curve,
        "peak_depth_cm": depth[i_peak],
        "R90_cm": distal_range(0.9),
        "R80_cm": distal_range(0.8),
        "R50_cm": distal_range(0.5),
        "peak_to_entrance": peak_val / entrance if entrance > 0 else float("nan"),
    }


def save_outputs(edep, res, cfg, stats):
    import matplotlib

    out_cfg = cfg["output"]
    grid_cfg = cfg["grid"]
    if not out_cfg.get("show_plot", False):
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LogNorm

    outdir = Path(out_cfg["directory"])
    outdir.mkdir(parents=True, exist_ok=True)

    E0 = cfg["beam"]["particle_energy_MeV"]
    curve = res["curve"]
    ylabel = "Energy deposited (MeV/cm)"
    if out_cfg.get("normalize_curve", True) and curve.max() > 0:
        curve = 100.0 * curve / curve.max()
        ylabel = "Relative dose (% of peak)"

    if out_cfg.get("save_csv", True):
        np.savetxt(
            outdir / "depth_dose.csv",
            np.column_stack([res["depth"], curve]),
            delimiter=",",
            header=f"depth_cm,{ylabel.replace(',', '')}",
            comments="",
        )

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    ax1.plot(res["depth"], curve, lw=1.6)
    ax1.axvline(
        res["R80_cm"],
        color="gray",
        ls="--",
        lw=0.8,
        label=f"R80 = {res['R80_cm']:.2f} cm",
    )
    ax1.set_xlabel("Depth z (cm)")
    ax1.set_ylabel(ylabel)
    ax1.set_title(f"Bragg curve ({E0:g} MeV, N={cfg['beam']['n_particles']})")
    ax1.grid(alpha=0.3)
    ax1.legend()

    norm = None
    if out_cfg.get("heatmap_log_scale", False) and edep.max() > 0:
        vmin = max(edep[edep > 0].min(), edep.max() * 1e-4)
        norm = LogNorm(vmin=vmin, vmax=edep.max())

    x_half = grid_cfg["x_half_width_cm"]
    im = ax2.imshow(
        edep,
        extent=[0, grid_cfg["z_max_cm"], -x_half, x_half],
        origin="lower",
        aspect="auto",
        cmap=out_cfg.get("heatmap_cmap", "inferno"),
        norm=norm,
    )
    ax2.set_xlabel("Depth z (cm)")
    ax2.set_ylabel("Lateral x (cm)")
    ax2.set_title("2D energy deposition")
    plt.colorbar(im, ax=ax2, label="Energy per bin (MeV)")
    fig.tight_layout()

    if out_cfg.get("save_png", True):
        fig.savefig(outdir / "bragg_peak.png", dpi=150)
    if out_cfg.get("show_plot", False):
        plt.show()
    plt.close(fig)

    accounted = stats["E_deposited"] + stats["escaped"] + stats["outside_grid"]
    e_balance = 100.0 * accounted / stats["E_init"] if stats["E_init"] > 0 else float("nan")

    lines = [
        f"Beam energy: {E0:g} MeV",
        f"Particles: {cfg['beam']['n_particles']}",
        f"Peak depth: {res['peak_depth_cm']:.3f} cm",
        f"Distal R90 / R80 / R50: {res['R90_cm']:.3f} / {res['R80_cm']:.3f} / {res['R50_cm']:.3f} cm",
        f"Peak-to-entrance ratio: {res['peak_to_entrance']:.2f}",
        f"Transport steps: {stats['steps']}",
        f"Energy escaped box: {stats['escaped']:.1f} MeV",
        f"Energy outside grid: {stats['outside_grid']:.1f} MeV",
        f"Energy accounted for: {e_balance:.4f}%",
    ]
    if cfg["transport"].get("nuclear_loss_per_cm", 0.0) > 0:
        lines.append(f"Nuclear interactions: {stats['nuclear_stops']}")

    summary = "\n".join(lines) + "\n"
    (outdir / "summary.txt").write_text(summary)
    print("\n" + summary)
    print(f"Saved outputs to {outdir.resolve()}")


def main():
    cfg_path = sys.argv[1] if len(sys.argv) > 1 else "config.yaml"
    cfg = load_config(cfg_path)
    rng = np.random.default_rng(cfg.get("random_seed"))

    n = cfg["beam"]["n_particles"]
    E0 = cfg["beam"]["particle_energy_MeV"]
    print(f"Running {n} particles at {E0:g} MeV...")

    t0 = time.time()
    edep, stats = simulate(cfg, rng)
    print(f"Done in {time.time() - t0:.1f} s")

    res = analyze(edep, cfg)
    save_outputs(edep, res, cfg, stats)


if __name__ == "__main__":
    main()
