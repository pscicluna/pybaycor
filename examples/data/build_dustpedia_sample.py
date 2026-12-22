"""Rebuild ``dustpedia_sample.csv`` from the DustPedia catalogues at CDS.

The example notebook reads the CSV written by this script, so it runs offline. Run it
again (``python examples/data/build_dustpedia_sample.py``) to regenerate the file from
the original tables:

* Nersesian et al. (2019, A&A 624, A80; CDS J/A+A/624/A80): CIGALE fits with the
  THEMIS dust model, giving stellar masses, star-formation rates, dust masses and dust
  temperatures with their uncertainties.
* De Vis et al. (2019, A&A 623, A5; CDS J/A+A/623/A5): global HI masses, with a flag
  that marks upper limits (non-detections) and confused sources, and the reference
  each HI flux was taken from.
* Boselli et al. (2014, A&A 564, A65; CDS J/A+A/564/A65): the HI data of the Herschel
  Reference Survey, the source of about half of the HI upper limits in the sample. It
  gives the rms noise from which each of its limits was computed.

The masses are read from the tables as CDS distributes them; VizieR's query interface
cuts the HI masses above 1e10 Msun to ``99999999999``. The reference, the flux and the
coordinates, which it gives in full, are read through it, from CDS or, if CDS does not
answer, from its mirror at the Harvard-Smithsonian Center for Astrophysics.

Quantities are copied unchanged from the catalogues (linear units); the notebook takes
logarithms and propagates the uncertainties itself. Three columns are added:

* ``hi_ref``: the reference of the HI flux (De Vis et al.);
* ``hi_rms_mjy``: the rms noise per channel given by Boselli et al. for the galaxies
  whose HI data come from them;
* ``e_mhi_limit``: the noise (1 sigma, in Msun) of each HI upper limit. The compiled
  limits are "as published" and "not calculated consistently between all the different
  references" (De Vis et al. 2019, Sect. 4.1):

  - Boselli et al. (2014, Eq. 17) define the limit as ``S = 5 x rms x 300 km/s``, with
    ``rms`` the noise per channel. The noise of a flux integrated over 300 km/s is
    ``rms x sqrt(300 km/s x dV)`` for channels of width ``dV``, so these limits lie
    ``5 sqrt(300 / dV)`` times their noise above zero: 27 sigma for the 10 km/s of
    ALFALFA (Haynes et al. 2011, Table 1, col. 9), and at least 19 sigma for the older
    Arecibo spectra of their other references, whose channel width we take to be
    20 km/s (an upper bound we chose because those papers could not be checked; a wider
    channel means a larger noise);
  - the level of the other limits is not documented. They are taken to be 3 sigma, the
    most cautious of the usual choices: the noise is a third of the limit.

One flag is corrected. De Vis et al. list NGC 4684 as an upper limit, citing Boselli et
al. (2014), but Boselli et al. (Table 12) list it as a detection (1.56 Jy km/s, taken
from Springob et al. 2005) without an uncertainty. It is kept as a detection, with no
uncertainty, as in the source.
"""

from __future__ import annotations

import io
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

CDS = "https://cdsarc.cds.unistra.fr/ftp"
# VizieR servers tried in turn: CDS, then its mirror at the CfA.
VIZIER = [
    "https://vizier.cds.unistra.fr/viz-bin/asu-tsv",
    "https://vizier.cfa.harvard.edu/viz-bin/asu-tsv",
]
OUT = Path(__file__).with_name("dustpedia_sample.csv")

# (column name, first byte, last byte), from the catalogues' ReadMe files.
THEMIS = [
    ("name", 1, 23),
    ("hubble_type", 45, 48),
    ("dist_mpc", 50, 61),
    ("sfr", 63, 70),
    ("e_sfr", 72, 79),
    ("mstar", 81, 89),
    ("e_mstar", 91, 99),
    ("mdust", 205, 213),
    ("e_mdust", 215, 223),
    ("tdust", 259, 264),
    ("e_tdust", 266, 271),
]
HI = [
    ("name", 1, 23),
    ("mhi", 126, 149),
    ("e_mhi", 151, 174),
    ("hi_flag", 238, 238),
]
# (VizieR column: name used here), read through the query interface.
HI_SOURCE = {
    "Name": "name",
    "RAJ2000": "ra",
    "DEJ2000": "dec",
    "FHI": "fhi",
    "r_FHI": "hi_ref",
}
HRS_HI = {
    "HRS": "hrs",
    "RAJ2000": "ra",
    "DEJ2000": "dec",
    "Det1": "hrs_detected",
    "rms": "hi_rms_mjy",
    "SHI": "hrs_shi",
    "Ref1": "hrs_hi_ref",
}

# Width (km/s) of the channels in which Boselli et al. give the rms noise. Their HI
# references are numbered from 41 in the VizieR table of references: 41 is ALFALFA
# (Haynes et al. 2011), whose noise is quoted at 10 km/s resolution. For the others
# (older Arecibo observations) 20 km/s is assumed; see the module docstring.
HRS_CHANNEL_WIDTH = {"41": 10.0}
HRS_CHANNEL_WIDTH_DEFAULT = 20.0
# Line width (km/s) and number of rms in the definition of the limits of Boselli et al.
HRS_LIMIT_WIDTH = 300.0
HRS_LIMIT_NRMS = 5.0
# Significance assumed for the other upper limits.
OTHER_LIMIT_SIGMA = 3.0


def read_cds(path: str, spec: list[tuple[str, int, int]]) -> pd.DataFrame:
    """Read a fixed-width CDS table, keeping the columns in ``spec``."""
    with urllib.request.urlopen(f"{CDS}/{path}", timeout=60) as response:
        text = response.read().decode()
    return pd.read_fwf(
        io.StringIO(text),
        colspecs=[(first - 1, last) for _, first, last in spec],
        names=[name for name, _, _ in spec],
        na_values=["-", "---"],
    )


def read_vizier(table: str, columns: dict[str, str]) -> pd.DataFrame:
    """Read the ``columns`` of a VizieR ``table`` as strings, renamed."""
    query = urllib.parse.urlencode(
        {"-source": table, "-out": ",".join(columns), "-out.max": "unlimited"}
    )
    errors = []
    for server in VIZIER:
        try:
            with urllib.request.urlopen(f"{server}?{query}", timeout=120) as response:
                text = response.read().decode()
            break
        except (urllib.error.URLError, TimeoutError) as err:
            errors.append(f"{server}: {err}")
    else:
        raise RuntimeError("no VizieR server answered:\n" + "\n".join(errors))
    lines = [line for line in text.splitlines() if line and not line.startswith("#")]
    # The header is followed by a line of units and a line of dashes.
    header = lines[0].split("\t")
    if header != list(columns):
        raise RuntimeError(f"unexpected columns in {table}: {header}")
    rows = [line.split("\t") for line in lines[3:]]
    frame = pd.DataFrame(rows, columns=header).apply(lambda col: col.str.strip())
    return frame.replace("", np.nan).rename(columns=columns)


def to_radians(ra: pd.Series, dec: pd.Series) -> tuple[np.ndarray, np.ndarray]:
    """Convert sexagesimal or decimal-degree coordinates to radians."""
    if ra.str.contains(" ").any():
        hms = ra.str.split(" ", expand=True).astype(float)
        dms = dec.str.lstrip("+-").str.split(" ", expand=True).astype(float)
        sign = np.where(dec.str.startswith("-"), -1.0, 1.0)
        ra_deg = 15 * (hms[0] + hms[1] / 60 + hms[2] / 3600)
        dec_deg = sign * (dms[0] + dms[1] / 60 + dms[2] / 3600)
    else:
        ra_deg, dec_deg = ra.astype(float), dec.astype(float)
    return np.radians(np.asarray(ra_deg)), np.radians(np.asarray(dec_deg))


def match_hrs(hi: pd.DataFrame, hrs: pd.DataFrame, max_arcsec: float = 10.0) -> pd.DataFrame:
    """Attach to each HI flux from Boselli+14 the nearest galaxy of their table."""
    ra1, dec1 = to_radians(hi["ra"], hi["dec"])
    ra2, dec2 = to_radians(hrs["ra"], hrs["dec"])
    cos_sep = np.sin(dec1)[:, None] * np.sin(dec2) + np.cos(dec1)[:, None] * np.cos(dec2) * np.cos(
        ra1[:, None] - ra2
    )
    sep = np.degrees(np.arccos(np.clip(cos_sep, -1, 1))) * 3600
    nearest = sep.argmin(axis=1)
    from_hrs = (hi["hi_ref"] == "Boselli2014").to_numpy()
    if (sep[from_hrs, nearest[from_hrs]] > max_arcsec).any():
        raise RuntimeError("an HI flux of Boselli+14 has no HRS galaxy within 10 arcsec")
    matched = hrs.iloc[nearest].reset_index(drop=True).drop(columns=["ra", "dec"])
    matched.loc[~from_hrs, :] = np.nan
    return pd.concat([hi.drop(columns=["ra", "dec"]).reset_index(drop=True), matched], axis=1)


def add_hi_limits(sample: pd.DataFrame, source: pd.DataFrame) -> pd.DataFrame:
    """Add ``hi_ref``, ``hi_rms_mjy`` and ``e_mhi_limit``, and correct NGC 4684.

    ``sample`` holds the merged catalogues, ``source`` the reference, flux and HRS data
    of each galaxy of De Vis+19 (from :func:`match_hrs`).
    """
    source = source.astype({"fhi": float, "hi_rms_mjy": float, "hrs_shi": float})
    sample = sample.merge(source, on="name", how="left", validate="one_to_one")
    from_hrs = sample["hi_ref"] == "Boselli2014"
    # The flux of Boselli+14 is the flux compiled by De Vis+19 (to the printed digits).
    if not np.allclose(sample.loc[from_hrs, "fhi"], sample.loc[from_hrs, "hrs_shi"], atol=0.011):
        raise RuntimeError("HI fluxes of De Vis+19 and Boselli+14 differ")

    # NGC 4684: an upper limit in De Vis+19, a detection in their source (Boselli+14,
    # Table 12, from Springob+05), which gives no uncertainty.
    relabel = from_hrs & (sample["hi_flag"] == 1) & (sample["hrs_detected"] == "1")
    if sample.loc[relabel, "name"].tolist() != ["NGC4684"]:
        raise RuntimeError(f"unexpected detections among the limits: {sample.loc[relabel, 'name']}")
    sample.loc[relabel, "hi_flag"] = 0
    sample.loc[relabel, "e_mhi"] = np.nan

    # Noise of each upper limit, in Msun (see the module docstring).
    limit = sample["hi_flag"] == 1
    hrs_limit = limit & from_hrs
    rms = sample.loc[hrs_limit, "hi_rms_mjy"] * 1e-3
    expected = HRS_LIMIT_NRMS * rms * HRS_LIMIT_WIDTH
    if not np.allclose(expected, sample.loc[hrs_limit, "fhi"], rtol=0.01, atol=0.011):
        raise RuntimeError("an upper limit of Boselli+14 is not 5 rms x 300 km/s")
    width = sample.loc[hrs_limit, "hrs_hi_ref"].map(HRS_CHANNEL_WIDTH)
    flux_noise = rms * np.sqrt(HRS_LIMIT_WIDTH * width.fillna(HRS_CHANNEL_WIDTH_DEFAULT))
    sample["e_mhi_limit"] = np.nan
    sample.loc[hrs_limit, "e_mhi_limit"] = (
        sample.loc[hrs_limit, "mhi"] * flux_noise / sample.loc[hrs_limit, "fhi"]
    )
    other_limit = limit & ~from_hrs
    sample.loc[other_limit, "e_mhi_limit"] = sample.loc[other_limit, "mhi"] / OTHER_LIMIT_SIGMA
    sample.loc[~from_hrs, "hi_rms_mjy"] = np.nan
    return sample.drop(columns=["fhi", "hrs", "hrs_detected", "hrs_shi", "hrs_hi_ref"])


def write(sample: pd.DataFrame) -> None:
    """Write the CSV with its header."""
    with OUT.open("w") as f:
        f.write(
            "# DustPedia galaxies with CIGALE/THEMIS fits (Nersesian+2019, J/A+A/624/A80)\n"
            "# and global HI masses (De Vis+2019, J/A+A/623/A5), built by\n"
            "# build_dustpedia_sample.py. Units: Msun, Msun/yr, K, Mpc.\n"
            "# hi_flag: 0 detected, 1 upper limit (mhi is the limit), 2 confused,\n"
            "# 3 detected and corrected for flux outside the ALFALFA beam; empty: no HI data.\n"
            "# NGC4684 is a detection (Boselli+2014, Table 12), not a limit as in De Vis+2019.\n"
            "# hi_ref: reference of the HI flux (De Vis+2019). hi_rms_mjy: rms noise per\n"
            "# channel of the HI spectrum, for fluxes from Boselli+2014 (J/A+A/564/A65).\n"
            "# e_mhi_limit: noise (1 sigma) of an upper limit: rms x sqrt(300 km/s x channel\n"
            "# width) for the limits of Boselli+2014, a third of the limit for the others.\n"
        )
        sample.to_csv(f, index=False, float_format="%.6g")
    print(f"wrote {len(sample)} galaxies to {OUT}")


def main() -> None:
    """Download the catalogues, merge them and write the CSV."""
    sed = read_cds("J/A+A/624/A80/themis.dat", THEMIS)
    hi = read_cds("J/A+A/623/A5/dp-hi.dat", HI)
    sample = sed.merge(hi, on="name", how="left", validate="one_to_one")
    # Galaxies without a CIGALE fit have no stellar mass, SFR or dust mass.
    sample = sample[sample["mstar"].notna()].reset_index(drop=True)
    sample["hi_flag"] = sample["hi_flag"].astype("Int64")
    source = match_hrs(
        read_vizier("J/A+A/623/A5/dp-hi", HI_SOURCE),
        read_vizier("J/A+A/564/A65/sample", HRS_HI),
    )
    write(add_hi_limits(sample, source))


if __name__ == "__main__":
    main()
