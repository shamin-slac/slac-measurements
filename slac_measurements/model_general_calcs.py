import time
from typing import Dict, Union

import numpy as np

from slac_devices.device import Device
from slac_devices.magnet import Magnet

from slac_devices.screen import Screen
from slac_devices.wire import Wire
from slac_model.model_general_calcs import build_quad_rmat, phase_advance


def quad_scan_optics(
    magnet: Magnet, beam_profile_device: Union[Screen, Wire], physics_model="BMAD"
) -> Dict:
    """Get rmat (6 x 6) from magnet to measurement device;
    get design twiss and energy at beginning of magnet"""
    rmat = get_rmat(magnet, beam_profile_device, physics_model)
    twiss = get_twiss(magnet, physics_model, True, "beg")
    energy = get_energy(magnet, physics_model, False, "beg")
    return {"rmat": rmat, "design_twiss": twiss, "energy": energy}


def get_optics_after_magnet(
    magnet: Magnet, beam_profile_device: Union[Screen, Wire], physics_model="BMAD"
) -> Dict:
    """Get rmat (6 x 6) from end of magnet to measurement device;
    get design twiss and energy at beginning of magnet"""
    full_rmat = get_rmat(magnet, beam_profile_device, physics_model)
    quad_rmat = get_rmat(magnet, magnet, physics_model)
    after_quad_rmat = full_rmat @ np.linalg.inv(quad_rmat)
    twiss = get_twiss(magnet, physics_model, True, "beg")
    energy = get_energy(magnet, physics_model, False, "beg")
    return {"after_quad_rmat": after_quad_rmat, "design_twiss": twiss, "energy": energy}


def multi_device_optics(
    beam_profile_devices: list[Union[Screen, Wire]], physics_model="BMAD"
) -> Dict:
    """Get rmat from reference device to all measurement devices (n x 6 x 6);
    get design twiss and energy at reference device"""
    rmat = []
    ref_index = int(len(beam_profile_devices) / 2)
    device_ref = beam_profile_devices[ref_index]
    for device in beam_profile_devices:
        rmat.append(get_rmat(device_ref, device, physics_model))
    rmat = np.array(rmat)
    twiss = get_twiss(device_ref, physics_model, True)
    energy = get_energy(device_ref, physics_model, False)
    return {"rmat": rmat, "design_twiss": twiss, "energy": energy}


def get_rmat(
    device1: Device,
    device2: Device,
    physics_model="BMAD",
    use_design=False,
    device1_pos="beg",
    device2_pos="end",
):
    """Get rmat from device1 to device2"""
    if physics_model == "BLEM":
        refresh_blem_model()
    else:
        time.sleep(2)
    model = _get_model_from_device(device1, physics_model, use_design=use_design)
    rmat = model.get_rmat(
        device1.name,
        device2.name,
        from_device_pos=device1_pos,
        to_device_pos=device2_pos,
    )

    return rmat


def get_twiss(device: Device, physics_model="BMAD", use_design=True, pos="mid"):
    """Get twiss at device"""
    if physics_model == "BLEM":
        refresh_blem_model()
    elif physics_model == "BMAD":
        time.sleep(2)
    model = _get_model_from_device(device, physics_model, use_design=use_design)
    twiss = model.get_twiss(device.name, pos=pos)

    return twiss


def get_energy(device: Device, physics_model="BMAD", use_design=False, pos="mid"):
    """Get energy at device"""
    if physics_model == "BLEM":
        refresh_blem_model()
    elif physics_model == "BMAD":
        time.sleep(2)
    model = _get_model_from_device(device, physics_model, use_design=use_design)
    energy = model.get_twiss(device.name, pos=pos)["p0c"]  # GeV
    if physics_model == "BMAD":
        energy = energy / 1e9  # BMAD service returns energy in eV

    return energy


def compute_auto_val(
    Mx, My, twx, twy, n, q_len, kmin, kmax, spread_deg=150, ngrid=2001
):
    """
    Mx, My   : 2x2 matrices quad exit -> screen (x block, y block)
    twx, twy : (beta0, alpha0) at quad entrance for each plane
    k        : x-plane focusing strength (1/m^2); y sees -k
    Returns k (n,), mu_x (n,), mu_y (n,) in radians
    """
    Mx, My = np.asarray(Mx), np.asarray(My)
    S = np.deg2rad(spread_deg)
    kg = np.linspace(kmin, kmax, ngrid)

    mux = np.unwrap(
        [phase_advance(Mx @ build_quad_rmat(k, q_len), *twx) for k in kg], period=np.pi
    )
    muy = np.unwrap(
        [phase_advance(My @ build_quad_rmat(-k, q_len), *twy) for k in kg], period=np.pi
    )

    for name, mu in (("x", mux), ("y", muy)):
        d = np.diff(mu)
        if not (np.all(d > 0) or np.all(d < 0)):
            raise RuntimeError(
                f"mu_{name}(k) not monotonic on [kmin, kmax]; narrow the range."
            )

    # shortest k-interval where both planes sweep >= S
    best = None
    for i in range(ngrid - 1):
        dx = np.abs(mux[i:] - mux[i])
        dy = np.abs(muy[i:] - muy[i])
        ok = np.nonzero((dx >= S) & (dy >= S))[0]
        if ok.size:
            w = kg[i + ok[0]] - kg[i]
            if best is None or w < best[0]:
                best = (w, i, i + ok[0])
    if best is None:
        i, j = 0, ngrid - 1
        print(
            "Warning: bounds don't allow the requested spread in both planes. "
            f"Using full range: x {np.rad2deg(abs(mux[-1] - mux[0])):.1f} deg, "
            f"y {np.rad2deg(abs(muy[-1] - muy[0])):.1f} deg"
        )
    else:
        _, i, j = best

    ks, mx, my = kg[i : j + 1], mux[i : j + 1], muy[i : j + 1]

    # combined phase coordinate: each plane normalized by its own sweep
    sx = np.abs(mx - mx[0]) / abs(mx[-1] - mx[0])
    sy = np.abs(my - my[0]) / abs(my[-1] - my[0])
    s = 0.5 * (sx + sy)  # monotonic in k, 0 -> 1
    k = np.interp(np.linspace(0, 1, n), s, ks)

    # realized phases, mod 180 deg, from the exact model
    mu_x = np.array([phase_advance(Mx @ build_quad_rmat(kk, q_len), *twx) for kk in k])
    mu_y = np.array([phase_advance(My @ build_quad_rmat(-kk, q_len), *twy) for kk in k])
    return k, mu_x, mu_y


def refresh_blem_model():
    from epics import PV
    import threading

    done = threading.Event()

    def on_change(pvname=None, value=None, **kwargs):
        if value == 0:
            done.set()

    # writing 1 to model ctrl PV causes BLEM model to update
    model_ctrl_pv = PV("BLEM:SYS0:1:MAT_MODEL:CTRL")
    model_ctrl_pv.add_callback(on_change)
    model_ctrl_pv.put(1, wait=True)  # blocks until write has processed
    done.wait()  # blocks until ctrl PV has reset to 0


def _get_model_from_device(device, physics_model, use_design=False):
    from meme.model import Model

    # Look for device beam path in meme beam paths
    beam_path = None
    for bp in device.metadata.beam_path:
        if bp in [
            "CU_HXR",
            "CU_SXR",
            "CU_SPEC",
            "SC_DIAG0",
            "SC_BSYD",
            "SC_HXR",
            "SC_SXR",
            "FACET2E",
        ]:
            beam_path = bp
            break
    if beam_path is None:
        raise ValueError("Valid beam path not found in device metadata.")

    return Model(beam_path, model_source=physics_model, use_design=use_design)
