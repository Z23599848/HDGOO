#!/usr/bin/env python3
"""Independent high-precision numerical verifier for the HDGOO research note.

Uses only the Python standard library (`decimal`, `math`, etc.) to independently
verify:
1. Equal 4-volume matching between a solid 4-ball and a solid 4-cone
   (analytical formulas and numerical integration of 3-ball slices).
2. Contact slice geometry, crossover inequality, and uniform-load pressure
   ratio (including the canonical benchmark delta/R = 0.01, alpha = 45 deg,
   corresponding to h/R = 0.01, theta = 45 deg, k = 1, q = 199^(3/2) ~ 2807.24).
3. Linear sheet field PDE solution, boundary continuity of f, f', and g_r at
   r = a, exterior degeneracy (ratio = 1 for r >= max(a_s, a_c)), central
   acceleration gradient ratio (T(a_c)/T(a_s) = q), and G_eff consistency.
4. Small-slope validity bounds sweep across delta/R and cone half-angle alpha.
5. All eight discrete Lean 4 declarations in HDGOO/Geometry.lean and
   HDGOO/Pressure.lean, plus a comment/string-aware static audit confirming
   zero `sorry`, `admit`, `axiom`, `unsafe`, `partial`, `implemented_by`, or
   `extern` tokens in HDGOO.lean and HDGOO/*.lean.

Notation mapping between CLI flags and paper symbols (paper/sections/*.tex):
  - `delta_over_r` corresponds to cut depth ratio h / R
  - `alpha_deg`    corresponds to cone half-angle theta (so k = tan(theta))
  - `coupling`     corresponds to force-law coupling alpha in g_3 = alpha grad f
"""

from __future__ import annotations

import argparse
from decimal import Decimal, getcontext, localcontext
from functools import lru_cache
import json
import math
from pathlib import Path
import re
import sys
from typing import Any, Iterable

WORKING_PRECISION = 60

EXPECTED_LEAN_THEOREMS = (
    "slice_factor",
    "tangent",
    "equator",
    "cone_smaller",
    "sample_identity",
    "exceeds",
    "unbounded",
    "pressure_order",
)

FORBIDDEN_LEAN_TOKENS = (
    "sorry",
    "admit",
    "axiom",
    "unsafe",
    "partial",
    "implemented_by",
    "extern",
)

DEFAULT_DELTA_RATIOS = (
    Decimal("0.0001"),
    Decimal("0.001"),
    Decimal("0.01"),
    Decimal("0.05"),
    Decimal("0.1"),
    Decimal("0.25"),
    Decimal("0.5"),
    Decimal("0.9"),
    Decimal("1.0"),
    Decimal("1.2"),
)

DEFAULT_ALPHA_DEGS = (
    Decimal("15"),
    Decimal("30"),
    Decimal("45"),
    Decimal("60"),
    Decimal("75"),
)


def _decimal_atan_inv(n: int, prec: int) -> Decimal:
    """Compute arctan(1/n) to `prec` decimal digits using Taylor series."""
    with localcontext() as ctx:
        ctx.prec = prec + 12
        n_dec = Decimal(n)
        inv_n2 = Decimal(1) / (n_dec * n_dec)
        term = Decimal(1) / n_dec
        total = term
        k = 1
        tol = Decimal(1).scaleb(-(prec + 8))
        while abs(term) > tol:
            term *= -inv_n2
            contribution = term / Decimal(2 * k + 1)
            total += contribution
            if abs(contribution) <= tol:
                break
            k += 1
        ctx.prec = prec
        return +total


@lru_cache(maxsize=8)
def decimal_pi(prec: int = WORKING_PRECISION) -> Decimal:
    """Compute pi to `prec` significant digits via Machin's formula."""
    with localcontext() as ctx:
        ctx.prec = prec + 12
        pi = Decimal(16) * _decimal_atan_inv(5, prec + 10) - Decimal(4) * _decimal_atan_inv(
            239, prec + 10
        )
        ctx.prec = prec
        return +pi


def decimal_sin_cos(x: Decimal, prec: int = WORKING_PRECISION) -> tuple[Decimal, Decimal]:
    """Compute (sin(x), cos(x)) for radian angle x using range reduction and Taylor series."""
    with localcontext() as ctx:
        ctx.prec = prec + 16
        pi = decimal_pi(prec + 16)
        two_pi = Decimal(2) * pi
        xr = x % two_pi
        tol = Decimal(1).scaleb(-(prec + 12))

        sin_term = xr
        sin_sum = sin_term
        n = 1
        while abs(sin_term) > tol:
            sin_term *= -(xr * xr) / Decimal((2 * n) * (2 * n + 1))
            sin_sum += sin_term
            n += 1

        cos_term = Decimal(1)
        cos_sum = cos_term
        n = 1
        while abs(cos_term) > tol:
            cos_term *= -(xr * xr) / Decimal((2 * n - 1) * (2 * n))
            cos_sum += cos_term
            n += 1

        ctx.prec = prec
        return +sin_sum, +cos_sum


def decimal_tan_deg(angle_deg: Decimal, prec: int = WORKING_PRECISION) -> Decimal:
    """Compute tan(angle_deg) for 0 < angle_deg < 90 in high-precision Decimal."""
    if angle_deg <= 0 or angle_deg >= 90:
        raise ValueError(f"Cone half-angle must satisfy 0 < alpha_deg < 90, got {angle_deg}")
    with localcontext() as ctx:
        ctx.prec = prec + 12
        pi = decimal_pi(prec + 12)
        rad = angle_deg * pi / Decimal(180)
        s, c = decimal_sin_cos(rad, prec + 12)
        ctx.prec = prec
        return +(s / c)


def decimal_sqrt(x: Decimal, prec: int = WORKING_PRECISION) -> Decimal:
    """Compute sqrt(x) to `prec` significant digits."""
    if x < 0:
        raise ValueError(f"Square root domain error: {x}")
    with localcontext() as ctx:
        ctx.prec = prec
        return x.sqrt()


def decimal_fourth_root(x: Decimal, prec: int = WORKING_PRECISION) -> Decimal:
    """Compute x^(1/4) to `prec` significant digits via two square roots."""
    if x < 0:
        raise ValueError(f"Fourth root domain error: {x}")
    with localcontext() as ctx:
        ctx.prec = prec + 8
        r = x.sqrt().sqrt()
        ctx.prec = prec
        return +r


def slice_radius_sq_ball(radius: Decimal, h: Decimal, prec: int = WORKING_PRECISION) -> Decimal:
    """Ball 3-slice squared radius: R^2 - (R - h)^2."""
    with localcontext() as ctx:
        ctx.prec = prec
        return radius * radius - (radius - h) * (radius - h)


def slice_volume_3d(a: Decimal, prec: int = WORKING_PRECISION) -> Decimal:
    """3-ball volume (4/3) * pi * a^3."""
    with localcontext() as ctx:
        ctx.prec = prec + 8
        pi = decimal_pi(prec + 8)
        vol = (Decimal(4) * pi / Decimal(3)) * (a * a * a)
        ctx.prec = prec
        return +vol


def _simpson_3ball_slice_integral(
    radius_fn,
    upper: Decimal,
    subintervals: int = 200,
    prec: int = WORKING_PRECISION,
) -> Decimal:
    """Composite Simpson's rule for int_0^upper (4/3)*pi*a(z)^3 dz."""
    if subintervals % 2 != 0:
        raise ValueError("subintervals must be even for Simpson's rule")
    with localcontext() as ctx:
        ctx.prec = prec + 10
        pi = decimal_pi(prec + 10)
        factor = Decimal(4) * pi / Decimal(3)
        dz = upper / Decimal(subintervals)
        acc = Decimal(0)
        for i in range(subintervals + 1):
            z = dz * Decimal(i)
            a = radius_fn(z)
            val = a * a * a
            if i == 0 or i == subintervals:
                weight = Decimal(1)
            elif i % 2 == 1:
                weight = Decimal(4)
            else:
                weight = Decimal(2)
            acc += weight * val
        result = factor * acc * dz / Decimal(3)
        ctx.prec = prec
        return +result


def matched_cone_dimensions(
    radius: Decimal,
    alpha_deg: Decimal,
    prec: int = WORKING_PRECISION,
) -> dict[str, Any]:
    """Compute equal-4-volume 4-ball and 4-cone dimensions and verify hypervolumes."""
    if radius <= 0:
        raise ValueError(f"radius must be positive, got {radius}")
    with localcontext() as ctx:
        ctx.prec = prec + 12
        pi = decimal_pi(prec + 12)
        k = decimal_tan_deg(alpha_deg, prec + 12)

        # Analytical 4-ball hypervolume: pi^2 * R^4 / 2
        v4_ball = (pi * pi * (radius ** 4)) / Decimal(2)

        # Matched height H = R * (3*pi / (2*k^3))^(1/4), base radius B = k * H
        height = radius * decimal_fourth_root(
            (Decimal(3) * pi) / (Decimal(2) * (k ** 3)), prec + 12
        )
        base_radius = k * height

        # Analytical 4-cone hypervolume: pi * B^3 * H / 3
        v4_cone = (pi * (base_radius ** 3) * height) / Decimal(3)
        rel_err = abs(v4_cone - v4_ball) / v4_ball

        # Independent numerical integration of 3-ball slices for the 4-cone
        # (exact for degree-3 polynomial integrand with even subintervals)
        v4_cone_quad = _simpson_3ball_slice_integral(
            lambda z: k * z, height, subintervals=100, prec=prec + 12
        )
        quad_rel_err_cone = abs(v4_cone_quad - v4_cone) / v4_cone

        # Independent numerical integration for 4-ball:
        # Substitute z = R*(1 - cos(phi)), dz = R*sin(phi) dphi, a = R*sin(phi)
        # => int_0^pi (4/3)*pi*R^4*sin^4(phi) dphi = pi^2*R^4/2
        subintervals = 200
        dphi = pi / Decimal(subintervals)
        acc = Decimal(0)
        for i in range(subintervals + 1):
            phi = dphi * Decimal(i)
            s, _ = decimal_sin_cos(phi, prec + 12)
            weight = Decimal(1) if i in (0, subintervals) else (Decimal(4) if i % 2 else Decimal(2))
            acc += weight * (s ** 4)
        v4_ball_quad = ((Decimal(4) * pi * (radius ** 4)) / Decimal(3)) * acc * dphi / Decimal(3)
        quad_rel_err_ball = abs(v4_ball_quad - v4_ball) / v4_ball

        return {
            "radius": radius,
            "alpha_deg": alpha_deg,
            "slope_k": +k,
            "cone_height": +height,
            "cone_base_radius": +base_radius,
            "v4_ball": +v4_ball,
            "v4_cone": +v4_cone,
            "hypervolume_rel_error": +rel_err,
            "v4_ball_quadrature": +v4_ball_quad,
            "v4_cone_quadrature": +v4_cone_quad,
            "ball_quadrature_rel_error": +quad_rel_err_ball,
            "cone_quadrature_rel_error": +quad_rel_err_cone,
        }


def contact_geometry(
    radius: Decimal,
    delta_over_r: Decimal,
    alpha_deg: Decimal,
    force: Decimal = Decimal("1"),
    prec: int = WORKING_PRECISION,
    dims: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Compute exact 4-ball vs matched 4-cone contact slice geometry and pressure ratio."""
    if radius <= 0 or delta_over_r <= 0 or force <= 0:
        raise ValueError("radius, delta_over_r, and force must all be positive")

    if dims is None:
        dims = matched_cone_dimensions(radius, alpha_deg, prec=prec)
    with localcontext() as ctx:
        ctx.prec = prec + 12
        k = dims["slope_k"]
        h = radius * delta_over_r
        height = dims["cone_height"]
        limit_h = min(Decimal(2) * radius, height)
        if not (Decimal(0) < h < limit_h):
            raise ValueError(
                f"Cut depth h={h} out of valid range (0, min(2R, H)={limit_h}) "
                f"for delta/R={delta_over_r}, alpha={alpha_deg} deg"
            )

        a_s_sq = slice_radius_sq_ball(radius, h, prec + 12)
        a_s_sq_factored = h * (Decimal(2) * radius - h)
        slice_identity_err = abs(a_s_sq - a_s_sq_factored)
        a_s = decimal_sqrt(a_s_sq, prec + 12)
        a_c = k * h

        v_s = slice_volume_3d(a_s, prec + 12)
        v_c = slice_volume_3d(a_c, prec + 12)

        p_s = force / v_s
        p_c = force / v_c

        q_from_volume = v_s / v_c
        q_from_pressure = p_c / p_s
        q_closed_form = (Decimal(1) / (k ** 3)) * decimal_sqrt(
            ((Decimal(2) * radius / h) - Decimal(1)) ** 3, prec + 12
        )
        q_formula_rel_err = abs(q_from_volume - q_closed_form) / q_closed_form

        crossover_delta_over_r = Decimal(2) / (Decimal(1) + k * k)
        cone_strictly_smaller = a_c < a_s
        crossover_holds = (
            (delta_over_r < crossover_delta_over_r and cone_strictly_smaller)
            or (delta_over_r > crossover_delta_over_r and a_c > a_s)
            or (
                abs(delta_over_r - crossover_delta_over_r) < Decimal("1e-45")
                and abs(a_c - a_s) < Decimal("1e-45")
            )
        )

        return {
            "radius": +radius,
            "delta_over_r": +delta_over_r,
            "depth_h": +h,
            "alpha_deg": +alpha_deg,
            "slope_k": +k,
            "force": +force,
            "cone_height": dims["cone_height"],
            "cone_base_radius": dims["cone_base_radius"],
            "v4_ball": dims["v4_ball"],
            "v4_cone": dims["v4_cone"],
            "hypervolume_rel_error": dims["hypervolume_rel_error"],
            "ball_quadrature_rel_error": dims["ball_quadrature_rel_error"],
            "cone_quadrature_rel_error": dims["cone_quadrature_rel_error"],
            "a_s": +a_s,
            "a_c": +a_c,
            "a_s_sq": +a_s_sq,
            "a_c_sq": +(a_c * a_c),
            "slice_identity_abs_error": +slice_identity_err,
            "v_s": +v_s,
            "v_c": +v_c,
            "p_s": +p_s,
            "p_c": +p_c,
            "pressure_ratio_q": +q_from_pressure,
            "pressure_ratio_closed_form": +q_closed_form,
            "pressure_ratio_rel_error": +q_formula_rel_err,
            "crossover_delta_over_r": +crossover_delta_over_r,
            "cone_strictly_smaller": cone_strictly_smaller,
            "crossover_holds": crossover_holds,
        }


def displacement_f(
    r: Decimal,
    a: Decimal,
    force: Decimal,
    tension: Decimal,
    prec: int = WORKING_PRECISION,
) -> Decimal:
    """Static sheet displacement f(r) solving -tau nabla^2 f = P 1_{r<a}, f(inf)=0."""
    with localcontext() as ctx:
        ctx.prec = prec + 12
        pi = decimal_pi(prec + 12)
        pref = force / (Decimal(4) * pi * tension)
        if r < a:
            val = pref * (Decimal(3) / (Decimal(2) * a) - (r * r) / (Decimal(2) * (a ** 3)))
        else:
            val = pref / r
        ctx.prec = prec
        return +val


def radial_slope_df(
    r: Decimal,
    a: Decimal,
    force: Decimal,
    tension: Decimal,
    prec: int = WORKING_PRECISION,
) -> Decimal:
    """Radial slope f'(r) of the static sheet displacement."""
    with localcontext() as ctx:
        ctx.prec = prec + 12
        pi = decimal_pi(prec + 12)
        pref = -force / (Decimal(4) * pi * tension)
        val = pref * (r / (a ** 3)) if r < a else pref / (r * r)
        ctx.prec = prec
        return +val


def radial_acceleration(
    r: Decimal,
    a: Decimal,
    force: Decimal,
    tension: Decimal,
    coupling: Decimal,
    prec: int = WORKING_PRECISION,
) -> Decimal:
    """Radial acceleration g_r(r) = coupling * f'(r)."""
    with localcontext() as ctx:
        ctx.prec = prec + 12
        val = coupling * radial_slope_df(r, a, force, tension, prec + 12)
        ctx.prec = prec
        return +val


def verify_linear_field(
    a_s: Decimal,
    a_c: Decimal,
    radius: Decimal,
    force: Decimal = Decimal("1"),
    tension: Decimal = Decimal("1"),
    coupling: Decimal = Decimal("1"),
    g4: Decimal = Decimal("1"),
    prec: int = WORKING_PRECISION,
) -> dict[str, Any]:
    """Verify field boundary continuity, PDE residual, exterior degeneracy, and gradients."""
    with localcontext() as ctx:
        ctx.prec = prec + 12
        pi = decimal_pi(prec + 12)
        eps_side = Decimal("1e-30")

        continuity_checks: dict[str, dict[str, Decimal]] = {}
        pde_residuals: dict[str, Decimal] = {}
        for label, a in (("ball", a_s), ("cone", a_c)):
            r_in = a * (Decimal(1) - eps_side)
            r_out = a * (Decimal(1) + eps_side)
            f_in = displacement_f(r_in, a, force, tension, prec + 12)
            f_out = displacement_f(r_out, a, force, tension, prec + 12)
            df_in = radial_slope_df(r_in, a, force, tension, prec + 12)
            df_out = radial_slope_df(r_out, a, force, tension, prec + 12)
            gr_in = radial_acceleration(r_in, a, force, tension, coupling, prec + 12)
            gr_out = radial_acceleration(r_out, a, force, tension, coupling, prec + 12)
            exact_f = force / (Decimal(4) * pi * tension * a)
            exact_df = -force / (Decimal(4) * pi * tension * a * a)
            exact_gr = coupling * exact_df

            continuity_checks[label] = {
                "f_jump_rel": +(abs(f_in - f_out) / abs(exact_f)),
                "df_jump_rel": +(abs(df_in - df_out) / abs(exact_df)),
                "gr_jump_rel": +(abs(gr_in - gr_out) / abs(exact_gr)),
                "f_boundary_err_rel": +(abs(f_out - exact_f) / abs(exact_f)),
                "gr_boundary_err_rel": +(abs(gr_out - exact_gr) / abs(exact_gr)),
            }

            # Verify -tau * (f'' + (2/r)*f') = P inside (r = a/2) and 0 outside (r = 2a)
            p_expected = force / slice_volume_3d(a, prec + 12)
            step_in = a * Decimal("1e-12")
            r_mid_in = a / Decimal(2)
            f_m = displacement_f(r_mid_in - step_in, a, force, tension, prec + 12)
            f_0 = displacement_f(r_mid_in, a, force, tension, prec + 12)
            f_p = displacement_f(r_mid_in + step_in, a, force, tension, prec + 12)
            fpp_in = (f_p - Decimal(2) * f_0 + f_m) / (step_in * step_in)
            fp_in = (f_p - f_m) / (Decimal(2) * step_in)
            lhs_in = -tension * (fpp_in + (Decimal(2) / r_mid_in) * fp_in)
            res_in = abs(lhs_in - p_expected) / p_expected

            r_mid_out = a * Decimal(2)
            step_out = a * Decimal("1e-12")
            fo_m = displacement_f(r_mid_out - step_out, a, force, tension, prec + 12)
            fo_0 = displacement_f(r_mid_out, a, force, tension, prec + 12)
            fo_p = displacement_f(r_mid_out + step_out, a, force, tension, prec + 12)
            fpp_out = (fo_p - Decimal(2) * fo_0 + fo_m) / (step_out * step_out)
            fp_out = (fo_p - fo_m) / (Decimal(2) * step_out)
            lhs_out = -tension * (fpp_out + (Decimal(2) / r_mid_out) * fp_out)
            res_out = abs(lhs_out) / p_expected

            pde_residuals[f"{label}_interior_rel"] = +res_in
            pde_residuals[f"{label}_exterior_rel"] = +res_out

        # Exterior degeneracy: r >= max(a_s, a_c)
        a_max = max(a_s, a_c)
        ext_multipliers = (Decimal("1"), Decimal("1.01"), Decimal("2"), Decimal("10"), Decimal("100"))
        max_ext_rel_diff = Decimal(0)
        g_eff = (coupling * g4) / (Decimal(4) * pi * tension)
        mass = force / g4
        max_geff_rel_err = Decimal(0)
        for mult in ext_multipliers:
            r = a_max * mult
            g_ball = radial_acceleration(r, a_s, force, tension, coupling, prec + 12)
            g_cone = radial_acceleration(r, a_c, force, tension, coupling, prec + 12)
            rel_diff = abs(g_cone - g_ball) / abs(g_ball)
            if rel_diff > max_ext_rel_diff:
                max_ext_rel_diff = rel_diff
            g_newton = -(g_eff * mass) / (r * r)
            geff_err = abs(g_ball - g_newton) / abs(g_newton)
            if geff_err > max_geff_rel_err:
                max_geff_rel_err = geff_err

        # Central acceleration gradient magnitude T(a) = |g_r'(0)| = coupling * P / (3*tau)
        p_s = force / slice_volume_3d(a_s, prec + 12)
        p_c = force / slice_volume_3d(a_c, prec + 12)
        t_s = (coupling * p_s) / (Decimal(3) * tension)
        t_c = (coupling * p_c) / (Decimal(3) * tension)
        t_ratio = t_c / t_s
        q_expected = p_c / p_s
        grad_ratio_rel_err = abs(t_ratio - q_expected) / q_expected

        # Also verify central gradient via g_r(r)/r at small r inside both regions
        r_probe = min(a_s, a_c) * Decimal("0.1")
        g_probe_s = radial_acceleration(r_probe, a_s, force, tension, coupling, prec + 12)
        g_probe_c = radial_acceleration(r_probe, a_c, force, tension, coupling, prec + 12)
        probe_ratio = abs(g_probe_c) / abs(g_probe_s)
        probe_ratio_rel_err = abs(probe_ratio - q_expected) / q_expected

        # Small-slope maximum |f'(r)| = F / (4*pi*tau*a^2)
        max_slope_s = force / (Decimal(4) * pi * tension * a_s * a_s)
        max_slope_c = force / (Decimal(4) * pi * tension * a_c * a_c)
        ref_slope = force / (Decimal(4) * pi * tension * radius * radius)
        slope_amp_s = max_slope_s / ref_slope
        slope_amp_c = max_slope_c / ref_slope
        slope_ratio = max_slope_c / max_slope_s

        # Verify slope_ratio == q^(2/3)
        q_cubed_check = abs((slope_ratio ** 3) - (q_expected ** 2)) / (q_expected ** 2)

        return {
            "continuity": continuity_checks,
            "pde_residuals": pde_residuals,
            "exterior_max_rel_diff": +max_ext_rel_diff,
            "g_eff": +g_eff,
            "g_eff_law_max_rel_err": +max_geff_rel_err,
            "central_gradient_ball": +t_s,
            "central_gradient_cone": +t_c,
            "central_gradient_ratio": +t_ratio,
            "central_gradient_ratio_rel_err": +grad_ratio_rel_err,
            "probe_gradient_ratio_rel_err": +probe_ratio_rel_err,
            "max_slope_ball": +max_slope_s,
            "max_slope_cone": +max_slope_c,
            "slope_amplification_ball": +slope_amp_s,
            "slope_amplification_cone": +slope_amp_c,
            "slope_ratio_cone_to_ball": +slope_ratio,
            "slope_ratio_power_law_rel_err": +q_cubed_check,
        }


def sweep_validity_bounds(
    delta_ratios: Iterable[Decimal] = DEFAULT_DELTA_RATIOS,
    alpha_degs: Iterable[Decimal] = DEFAULT_ALPHA_DEGS,
    radius: Decimal = Decimal("1"),
    force: Decimal = Decimal("1"),
    tension: Decimal = Decimal("1"),
    prec: int = WORKING_PRECISION,
) -> dict[str, Any]:
    """Sweep contact geometry and small-slope bounds across delta/R and alpha."""
    rows: list[dict[str, Any]] = []
    skipped_out_of_domain: list[dict[str, str]] = []
    all_crossover_hold = True
    all_monotone_depth = True
    all_monotone_angle = True
    all_boundary_continuous = True

    alpha_list = list(alpha_degs)
    delta_list = list(delta_ratios)

    by_alpha: dict[str, list[tuple[Decimal, Decimal]]] = {}
    by_delta: dict[str, list[tuple[Decimal, Decimal]]] = {}

    for alpha in alpha_list:
        dims = matched_cone_dimensions(radius, alpha, prec=prec)
        limit_h = min(Decimal(2) * radius, dims["cone_height"])
        for delta_r in delta_list:
            h = radius * delta_r
            if not (Decimal(0) < h < limit_h):
                skipped_out_of_domain.append(
                    {
                        "delta_over_r": str(delta_r),
                        "alpha_deg": str(alpha),
                        "reason": f"h/R={delta_r} >= min(2, H/R)={limit_h / radius:.6g}",
                    }
                )
                continue

            geom = contact_geometry(radius, delta_r, alpha, force=force, prec=prec, dims=dims)
            field = verify_linear_field(
                geom["a_s"], geom["a_c"], radius, force=force, tension=tension, prec=prec
            )

            all_crossover_hold = all_crossover_hold and geom["crossover_holds"]
            for side in ("ball", "cone"):
                c = field["continuity"][side]
                if c["f_jump_rel"] > Decimal("1e-25") or c["gr_jump_rel"] > Decimal("1e-25"):
                    all_boundary_continuous = False

            q = geom["pressure_ratio_q"]
            by_alpha.setdefault(str(alpha), []).append((delta_r, q))
            by_delta.setdefault(str(delta_r), []).append((alpha, q))

            rows.append(
                {
                    "delta_over_r": str(delta_r),
                    "alpha_deg": str(alpha),
                    "a_s_over_r": f"{geom['a_s'] / radius:.10g}",
                    "a_c_over_r": f"{geom['a_c'] / radius:.10g}",
                    "pressure_ratio_q": f"{q:.10g}",
                    "crossover_delta_over_r": f"{geom['crossover_delta_over_r']:.10g}",
                    "cone_strictly_smaller": geom["cone_strictly_smaller"],
                    "slope_amp_ball": f"{field['slope_amplification_ball']:.10g}",
                    "slope_amp_cone": f"{field['slope_amplification_cone']:.10g}",
                    "slope_ratio": f"{field['slope_ratio_cone_to_ball']:.10g}",
                    "small_slope_s0_for_0p01_cone": f"{Decimal('0.01') / field['slope_amplification_cone']:.6e}",
                    "small_slope_s0_for_0p01_ball": f"{Decimal('0.01') / field['slope_amplification_ball']:.6e}",
                }
            )

    for pts in by_alpha.values():
        pts_sorted = sorted(pts, key=lambda pair: pair[0])
        for (_, q_small_h), (_, q_large_h) in zip(pts_sorted, pts_sorted[1:]):
            if not (q_small_h > q_large_h):
                all_monotone_depth = False

    for pts in by_delta.values():
        pts_sorted = sorted(pts, key=lambda pair: pair[0])
        for (_, q_small_a), (_, q_large_a) in zip(pts_sorted, pts_sorted[1:]):
            if not (q_small_a > q_large_a):
                all_monotone_angle = False

    passed = (
        len(rows) > 0
        and all_crossover_hold
        and all_monotone_depth
        and all_monotone_angle
        and all_boundary_continuous
    )
    return {
        "passed": passed,
        "valid_points": len(rows),
        "skipped_out_of_domain": skipped_out_of_domain,
        "all_crossover_hold": all_crossover_hold,
        "all_monotone_decreasing_with_depth": all_monotone_depth,
        "all_monotone_decreasing_with_angle": all_monotone_angle,
        "all_boundary_continuous": all_boundary_continuous,
        "samples": rows,
    }


def _lean_slice_sq(r: int, h: int) -> int:
    return r * r - (r - h) * (r - h)


def _lean_ratio_sq(n: int) -> int:
    return (2 * n + 1) ** 3


def verify_lean_witnesses(max_n: int = 120, int_bound: int = 12) -> dict[str, Any]:
    """Independently check every discrete statement in Geometry.lean and Pressure.lean."""
    checks: dict[str, dict[str, Any]] = {}

    # 1. slice_factor: sliceSq R h = h * (2*R - h)
    slice_factor_cases = 0
    slice_factor_ok = True
    extra_ints = (-100000, -999, 0, 1, 99, 100, 100000)
    grid = tuple(range(-int_bound, int_bound + 1)) + extra_ints
    for r in grid:
        for h in grid:
            slice_factor_cases += 1
            if _lean_slice_sq(r, h) != h * (2 * r - h):
                slice_factor_ok = False
    checks["slice_factor"] = {"passed": slice_factor_ok, "cases_checked": slice_factor_cases}

    # 2. tangent: sliceSq R 0 = 0
    tangent_ok = all(_lean_slice_sq(r, 0) == 0 for r in grid)
    checks["tangent"] = {"passed": tangent_ok, "cases_checked": len(grid)}

    # 3. equator: sliceSq R R = R^2
    equator_ok = all(_lean_slice_sq(r, r) == r * r for r in grid)
    checks["equator"] = {"passed": equator_ok, "cases_checked": len(grid)}

    # 4. cone_smaller: 0 < h < R => h^2 < sliceSq R h
    cone_cases = 0
    cone_ok = True
    for r in range(2, 40):
        for h in range(1, r):
            cone_cases += 1
            if not (h * h < _lean_slice_sq(r, h)):
                cone_ok = False
    for r, h in ((100, 1), (1000, 1), (10000, 9999)):
        cone_cases += 1
        if not (h * h < _lean_slice_sq(r, h)):
            cone_ok = False
    checks["cone_smaller"] = {"passed": cone_ok, "cases_checked": cone_cases}

    # 5. sample_identity: (sliceSq (n + 1) 1)^3 = ratioSq n
    sample_ns = list(range(0, max_n + 1)) + [500, 1000, 10000]
    sample_ok = all((_lean_slice_sq(n + 1, 1) ** 3) == _lean_ratio_sq(n) for n in sample_ns)
    # Highlight benchmark n = 99 => h/R = 1/100 => ratioSq(99) = 199^3 = 7880599
    benchmark_n99 = _lean_ratio_sq(99)
    checks["sample_identity"] = {
        "passed": sample_ok and benchmark_n99 == 199 ** 3,
        "cases_checked": len(sample_ns),
        "benchmark_n99_ratio_sq": benchmark_n99,
    }

    # 6. exceeds: n < ratioSq n
    exceeds_ok = all(n < _lean_ratio_sq(n) for n in sample_ns)
    checks["exceeds"] = {"passed": exceeds_ok, "cases_checked": len(sample_ns)}

    # 7. unbounded: forall B : Nat, exists n, B < ratioSq n (witness n = B)
    bounds = (0, 1, 2, 10, 100, 2807, 10 ** 6, 10 ** 12, 10 ** 18)
    unbounded_ok = all(b < _lean_ratio_sq(b) for b in bounds)
    checks["unbounded"] = {"passed": unbounded_ok, "bounds_checked": len(bounds)}

    # 8. pressure_order: 0 < F, 0 < small < large => F * small < F * large
    order_cases = 0
    order_ok = True
    for f_val in (1, 2, 7, 1000):
        for small in (1, 2, 10, 99):
            for large in (small + 1, small + 5, small * 10):
                order_cases += 1
                if not (f_val * small < f_val * large):
                    order_ok = False
    checks["pressure_order"] = {"passed": order_ok, "cases_checked": order_cases}

    all_passed = all(item["passed"] for item in checks.values())
    return {"passed": all_passed, "theorems": checks}


def strip_lean_comments_and_strings(source: str) -> str:
    """Strip Lean 4 `--` comments, nested `/- ... -/` block comments, and string literals."""
    out: list[str] = []
    i = 0
    n = len(source)
    block_depth = 0
    in_string = False

    while i < n:
        ch = source[i]
        nxt = source[i + 1] if i + 1 < n else ""

        if block_depth > 0:
            if ch == "/" and nxt == "-":
                block_depth += 1
                i += 2
            elif ch == "-" and nxt == "/":
                block_depth -= 1
                i += 2
            else:
                if ch == "\n":
                    out.append("\n")
                i += 1
            continue

        if in_string:
            if ch == "\\" and i + 1 < n:
                if nxt == "\n":
                    out.append("\n")
                i += 2
            elif ch == '"':
                in_string = False
                out.append(" ")
                i += 1
            else:
                if ch == "\n":
                    out.append("\n")
                i += 1
            continue

        if ch == "-" and nxt == "-":
            while i < n and source[i] != "\n":
                i += 1
            continue
        if ch == "/" and nxt == "-":
            block_depth = 1
            i += 2
            continue
        if ch == '"':
            in_string = True
            out.append(" ")
            i += 1
            continue

        out.append(ch)
        i += 1

    return "".join(out)


def audit_lean_source_text(
    source: str,
    rel_path: str,
    forbidden_tokens: tuple[str, ...] = FORBIDDEN_LEAN_TOKENS,
) -> dict[str, Any]:
    """Scan a single Lean source string for forbidden tokens and theorem declarations."""
    cleaned = strip_lean_comments_and_strings(source)
    violations: list[dict[str, Any]] = []
    for lineno, line in enumerate(cleaned.splitlines(), start=1):
        for token in forbidden_tokens:
            if re.search(rf"\b{re.escape(token)}\b", line):
                violations.append({"file": rel_path, "line": lineno, "token": token})
    declared = re.findall(r"\btheorem\s+([A-Za-z_][A-Za-z0-9_']*)\b", cleaned)
    return {
        "file": rel_path,
        "violations": violations,
        "theorems": declared,
    }


def audit_lean_files(repo_root: Path) -> dict[str, Any]:
    """Audit HDGOO.lean and all HDGOO/**/*.lean files for zero sorry/axiom tokens."""
    lean_files: list[Path] = []
    entry = repo_root / "HDGOO.lean"
    if entry.is_file():
        lean_files.append(entry)
    pkg_dir = repo_root / "HDGOO"
    if pkg_dir.is_dir():
        lean_files.extend(sorted(pkg_dir.rglob("*.lean")))

    violations: list[dict[str, Any]] = []
    found_theorems: list[str] = []
    audited_files: list[str] = []

    for path in lean_files:
        rel = path.relative_to(repo_root).as_posix()
        audited_files.append(rel)
        result = audit_lean_source_text(path.read_text(encoding="utf-8"), rel)
        violations.extend(result["violations"])
        found_theorems.extend(result["theorems"])

    missing_theorems = [name for name in EXPECTED_LEAN_THEOREMS if name not in found_theorems]
    passed = len(audited_files) > 0 and len(violations) == 0 and len(missing_theorems) == 0
    return {
        "passed": passed,
        "files_audited": audited_files,
        "violations": violations,
        "theorems_found": found_theorems,
        "missing_theorems": missing_theorems,
    }


def run_all_verifications(
    repo_root: Path,
    delta_over_r: Decimal = Decimal("0.01"),
    alpha_deg: Decimal = Decimal("45"),
    radius: Decimal = Decimal("1"),
    force: Decimal = Decimal("1"),
    tension: Decimal = Decimal("1"),
    coupling: Decimal = Decimal("1"),
    g4: Decimal = Decimal("1"),
) -> dict[str, Any]:
    """Execute the full HDGOO independent verification suite and return a structured report."""
    getcontext().prec = WORKING_PRECISION

    geom = contact_geometry(radius, delta_over_r, alpha_deg, force=force)
    field = verify_linear_field(
        geom["a_s"],
        geom["a_c"],
        radius,
        force=force,
        tension=tension,
        coupling=coupling,
        g4=g4,
    )
    sweep = sweep_validity_bounds(radius=radius, force=force, tension=tension)
    lean_witnesses = verify_lean_witnesses()
    lean_audit = audit_lean_files(repo_root)

    # Check quantitative assertions
    assertions = {
        "matched_hypervolume": geom["hypervolume_rel_error"] < Decimal("1e-45"),
        "ball_quadrature_matches": geom["ball_quadrature_rel_error"] < Decimal("1e-10"),
        "cone_quadrature_matches": geom["cone_quadrature_rel_error"] < Decimal("1e-45"),
        "slice_identity_exact": geom["slice_identity_abs_error"] < Decimal("1e-50"),
        "pressure_ratio_formula_exact": geom["pressure_ratio_rel_error"] < Decimal("1e-45"),
        "crossover_holds": geom["crossover_holds"],
        "ball_boundary_continuous": (
            field["continuity"]["ball"]["f_jump_rel"] < Decimal("1e-25")
            and field["continuity"]["ball"]["df_jump_rel"] < Decimal("1e-25")
            and field["continuity"]["ball"]["gr_jump_rel"] < Decimal("1e-25")
        ),
        "cone_boundary_continuous": (
            field["continuity"]["cone"]["f_jump_rel"] < Decimal("1e-25")
            and field["continuity"]["cone"]["df_jump_rel"] < Decimal("1e-25")
            and field["continuity"]["cone"]["gr_jump_rel"] < Decimal("1e-25")
        ),
        "pde_residuals_small": all(v < Decimal("1e-15") for v in field["pde_residuals"].values()),
        "exterior_degeneracy": field["exterior_max_rel_diff"] < Decimal("1e-45"),
        "g_eff_inverse_square": field["g_eff_law_max_rel_err"] < Decimal("1e-45"),
        "central_gradient_ratio_matches_q": field["central_gradient_ratio_rel_err"] < Decimal("1e-45"),
        "probe_gradient_ratio_matches_q": field["probe_gradient_ratio_rel_err"] < Decimal("1e-45"),
        "slope_power_law_exact": field["slope_ratio_power_law_rel_err"] < Decimal("1e-45"),
        "validity_sweep_passed": sweep["passed"],
        "lean_witnesses_passed": lean_witnesses["passed"],
        "lean_static_audit_passed": lean_audit["passed"],
    }

    # Verify benchmark ~2807.24:1 when called with default canonical parameters
    if delta_over_r == Decimal("0.01") and alpha_deg == Decimal("45"):
        exact_q = decimal_sqrt(Decimal(199 ** 3), WORKING_PRECISION)
        assertions["benchmark_ratio_matches_199_3_2"] = (
            abs(geom["pressure_ratio_q"] - exact_q) < Decimal("1e-45")
            and abs(
                geom["pressure_ratio_q"] * geom["pressure_ratio_q"] - Decimal(199 ** 3)
            )
            < Decimal("1e-45")
        )

    all_passed = all(assertions.values())

    def _to_jsonable(obj: Any) -> Any:
        if isinstance(obj, Decimal):
            return format(obj, ".15g")
        if isinstance(obj, dict):
            return {k: _to_jsonable(v) for k, v in obj.items()}
        if isinstance(obj, (list, tuple)):
            return [_to_jsonable(v) for v in obj]
        return obj

    return {
        "passed": all_passed,
        "parameters": {
            "delta_over_r": str(delta_over_r),
            "alpha_deg": str(alpha_deg),
            "radius": str(radius),
            "force": str(force),
            "tension": str(tension),
            "coupling": str(coupling),
            "g4": str(g4),
            "working_precision_digits": WORKING_PRECISION,
        },
        "assertions": assertions,
        "geometry": _to_jsonable(geom),
        "field": _to_jsonable(field),
        "validity_sweep": _to_jsonable(sweep),
        "lean_witnesses": lean_witnesses,
        "lean_static_audit": lean_audit,
    }


def _format_human_report(report: dict[str, Any]) -> str:
    p = report["parameters"]
    g = report["geometry"]
    f = report["field"]
    s = report["validity_sweep"]
    lw = report["lean_witnesses"]
    la = report["lean_static_audit"]

    lines = [
        "HDGOO Independent Numerical & Formal Verification Report",
        "=" * 58,
        f"Parameters: delta/R = h/R = {p['delta_over_r']}, alpha = theta = {p['alpha_deg']} deg "
        f"(precision = {p['working_precision_digits']} digits)",
        "",
        "1. Matched 4-Volume Contact Geometry",
        f"   Slope k = tan(alpha)         : {g['slope_k']}",
        f"   Ball 4-volume V4_ball        : {g['v4_ball']}",
        f"   Cone height H / R            : {g['cone_height']}",
        f"   Cone base radius B / R       : {g['cone_base_radius']}",
        f"   Cone 4-volume V4_cone        : {g['v4_cone']}",
        f"   Hypervolume rel error        : {g['hypervolume_rel_error']}",
        f"   Ball contact radius a_s / R  : {g['a_s']}",
        f"   Cone contact radius a_c / R  : {g['a_c']}",
        f"   Ball 3-slice volume V_s      : {g['v_s']}",
        f"   Cone 3-slice volume V_c      : {g['v_c']}",
        f"   Pressure ratio q = P_c / P_s : {g['pressure_ratio_q']}",
        f"   Closed-form q rel error      : {g['pressure_ratio_rel_error']}",
        f"   Crossover depth h_cross / R  : {g['crossover_delta_over_r']}",
        "",
        "2. Linear Field Model & Small-Slope Bounds",
        f"   Ball continuity (f/f'/g_r)   : {f['continuity']['ball']['f_jump_rel']} / "
        f"{f['continuity']['ball']['df_jump_rel']} / {f['continuity']['ball']['gr_jump_rel']}",
        f"   Cone continuity (f/f'/g_r)   : {f['continuity']['cone']['f_jump_rel']} / "
        f"{f['continuity']['cone']['df_jump_rel']} / {f['continuity']['cone']['gr_jump_rel']}",
        f"   Exterior max rel difference  : {f['exterior_max_rel_diff']}",
        f"   Central gradient ratio       : {f['central_gradient_ratio']}",
        f"   Gradient vs q rel error      : {f['central_gradient_ratio_rel_err']}",
        f"   Max slope amp (ball / cone)  : {f['slope_amplification_ball']} / "
        f"{f['slope_amplification_cone']}",
        f"   Slope ratio cone/ball        : {f['slope_ratio_cone_to_ball']}",
        "",
        "3. Validity Sweep (delta/R x alpha)",
        f"   Valid grid points checked    : {s['valid_points']} "
        f"(skipped out-of-domain: {len(s['skipped_out_of_domain'])})",
        f"   Crossover holds everywhere   : {s['all_crossover_hold']}",
        f"   Monotone in depth / angle    : {s['all_monotone_decreasing_with_depth']} / "
        f"{s['all_monotone_decreasing_with_angle']}",
        "",
        "4. Lean 4 Discrete Witnesses & Static Audit",
        f"   Witness theorems passed      : {lw['passed']} ({len(lw['theorems'])} / 8)",
        f"   n=99 benchmark ratioSq(99)   : {lw['theorems']['sample_identity']['benchmark_n99_ratio_sq']}",
        f"   Files audited                : {', '.join(la['files_audited'])}",
        f"   Forbidden token violations   : {len(la['violations'])}",
        f"   Missing theorem declarations : {la['missing_theorems']}",
        "",
        "Summary Assertions:",
    ]
    for name, ok in report["assertions"].items():
        status = "PASS" if ok else "FAIL"
        lines.append(f"   [{status}] {name}")
    lines.append("")
    lines.append("OVERALL: PASS" if report["passed"] else "OVERALL: FAIL")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    default_repo_root = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(
        description="Independent numerical verifier and Lean static auditor for HDGOO."
    )
    parser.add_argument(
        "--delta-over-r",
        type=Decimal,
        default=Decimal("0.01"),
        help="Cut depth ratio delta/R (= h/R in paper). Default: 0.01",
    )
    parser.add_argument(
        "--alpha-deg",
        type=Decimal,
        default=Decimal("45"),
        help="Cone half-angle in degrees (= theta in paper). Default: 45",
    )
    parser.add_argument(
        "--repo-root",
        type=Path,
        default=default_repo_root,
        help="Repository root containing HDGOO.lean and HDGOO/*.lean.",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Emit structured JSON output.",
    )
    args = parser.parse_args(argv)

    try:
        report = run_all_verifications(
            repo_root=args.repo_root.resolve(),
            delta_over_r=args.delta_over_r,
            alpha_deg=args.alpha_deg,
        )
    except Exception as exc:
        if args.json:
            print(json.dumps({"passed": False, "error": str(exc)}, indent=2))
        else:
            print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    if args.json:
        print(json.dumps(report, indent=2))
    else:
        print(_format_human_report(report))

    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
