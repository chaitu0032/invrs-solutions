"""Writes claims.json: each design to score, where it comes from and its recorded score."""

import json
import pathlib

LEADERBOARD = "ed27c5c872940658e637ef37b6554e01785bd04c"
OURS = {"main": "HEAD"}  # Commit that holds our designs.
# Task, challenge, branch, path, recorded score, settings of that score, status of the claim.
DESIGNS = (
    ("bend", "ceviche_waveguide_bend", "main",
     "results/ceviche/ceviche_waveguide_bend/params_binary.npz",
     0.9385179554007291, "gym default", "claimed"),
    ("mode", "ceviche_mode_converter", "main",
     "results/ceviche/ceviche_mode_converter/params_binary.npz",
     0.9310848528339066, "gym default", "claimed"),
    ("beam", "ceviche_beam_splitter", "main",
     "results/ceviche/ceviche_beam_splitter/params_binary.npz",
     0.4607440398493264, "gym default", "claimed"),
    ("power", "ceviche_power_splitter", "main",
     "results/ceviche/ceviche_power_splitter/params_binary.npz",
     0.09424661638873623, "gym default", "claimed"),
    ("wdm", "ceviche_wdm", "main", "results/ceviche/ceviche_wdm/params_binary.npz",
     0.5767743683025294, "gym default", "claimed"),
    ("metalens", "metalens", "main", "results/metalens/design.csv",
     28.636294847079128, "gym default (280 terms, 25 layers)", "claimed"),
    ("photon", "photon_extractor", "main", "results/photon_extractor/best_design.npz",
     15.041916458169123, "gym default", "claimed"),
    ("splitter", "diffractive_splitter", "main",
     "results/diffractive_splitter/designs/polish_seed2_rank01.json",
     0.7414825965241423, "leaderboard (1000 terms)", "claimed"),
    ("atoms-best", "meta_atom_library", "main", "results/meta_atom_library/design.json",
     0.9795316277377665, "leaderboard (300 terms)", "claimed"),
)
# Task, challenge, solution file, leaderboard commit that still holds it if it was removed.
PUBLISHED = (
    ("pub-bend", "ceviche_waveguide_bend", "240630_rahulkpadhy_waveguide_bend_Aadi_Rahul.csv", None),
    ("pub-bend-old", "ceviche_waveguide_bend",
     "220608_mfschubert_waveguide_bend_schubert_00.csv", "b90d0d6"),
    ("pub-mode", "ceviche_mode_converter",
     "230115_ianwilliamson_converter_generator_circle_6_x47530832_w65_s909.csv", None),
    ("pub-mode-legal", "ceviche_mode_converter",
     "230115_ianwilliamson_converter_generator_circle_8_x47530832_w50_s956.csv", None),
    ("pub-beam-old", "ceviche_beam_splitter",
     "220608_mfschubert_beam_splitter_schubert_00.csv", "43ede06"),
    ("pub-power", "ceviche_power_splitter", "240812_mfschubert_gym_levelset_example.csv", None),
    ("pub-wdm-old", "ceviche_wdm", "220608_mfschubert_wdm_schubert_00.csv", "43ede06"),
    ("pub-metalens", "metalens", "230307_raelch_070nm.csv", None),
    ("pub-metalens-legal", "metalens",
     "240709_mfschubert_2b839ac48f77ac3fa9730c66ffed1f325833df4544a1b5f11beda392a0ad7438.csv", None),
    ("pub-photon", "photon_extractor",
     "240118_mfschubert_94f960998a248fbf49015f50850e5d519424e0f9cbe016bdde4c6f31c49414dc.json", None),
    ("pub-splitter", "diffractive_splitter",
     "240413_mfschubert_40b6a186a2ad09fe4a4a9e8fbce60f5d38e39bf11f17102c0005612d8eb6df7b.json", None),
    ("pub-atoms", "meta_atom_library",
     "241024_mfschubert_a522d59bd3da6f788398482bf559d58ef86530bf8ed491b602087d2d64ac6c86.json", None),
    ("pub-atoms-legal", "meta_atom_library",
     "241024_mfschubert_5bf2b099f06a1e800f27a4f9c913d7de23d5028d5bce38ad82309c3e190da1f6.json", None),
    ("pub-bayer", "bayer_sorter",
     "240325_mfschubert_49ca0bd2450f982c7980208fb1fd88222c3a28694e49d205e51acf107febb17d.json", None),
    ("pub-bayer-legal", "bayer_sorter",
     "240325_mfschubert_02d89d3df06fee343a4fb01652e5f5d0cd72d2312d6eb4d422fa0ba469cf1277.json", None),
    ("pub-grating", "metagrating",
     "240710_mfschubert_f86277871e4c38c9e6209938acee7f3c8de2cd476fd52e59a6d35e204ed81f49.json", None),
)


def ours(row: tuple) -> dict:
    """Return the entry of one of our designs."""
    task, challenge, branch, path, score, settings, status = row
    return {"task": task, "challenge": challenge, "role": "ours", "branch": branch,
            "commit": OURS[branch], "path": path, "recorded_score": score,
            "recorded_with": settings, "claim_status": status}


def published(row: tuple) -> dict:
    """Return the entry of a leaderboard design; its score is read from leaderboard.txt."""
    task, challenge, name, removed = row
    return {"task": task, "challenge": challenge, "role": "published",
            "commit": removed or LEADERBOARD, "archived": removed is not None,
            "path": f"challenges/{challenge}/solutions/{name}"}


if __name__ == "__main__":
    content = {"leaderboard_commit": LEADERBOARD,
               "entries": [*map(ours, DESIGNS), *map(published, PUBLISHED)]}
    target = pathlib.Path(__file__).with_name("claims.json")
    target.write_text(json.dumps(content, indent=1) + "\n")
