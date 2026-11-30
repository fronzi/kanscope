"""Fast checks of the pure logic in kanscope.viz (no model training)."""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pytest

from kanscope import viz
from kanscope.viz.export import _free_stem


def test_overlap_detected():
    fig, ax = plt.subplots(figsize=(2, 2))
    ax.text(0.5, 0.5, "overlapping label", ha="center")
    ax.text(0.5, 0.5, "another label", ha="center")
    assert any("overlap" in m for m in viz.check_figure(fig))
    plt.close(fig)


def test_clean_figure_passes():
    for th in viz.THEMES:
        with viz.theme(th):
            fig, ax = plt.subplots(figsize=(viz.width_in("single"), 2.0))
            ax.plot(np.linspace(0, 1, 10), np.linspace(0, 1, 10) ** 2)
            ax.set_xlabel("$T$ (K)")
            ax.set_ylabel("$E$ (eV)")
            assert viz.check_figure(fig) == []
            plt.close(fig)


def test_text_outside_canvas_detected():
    fig, ax = plt.subplots(figsize=(2, 2))
    fig.text(1.05, 0.5, "outside")
    assert any("outside" in m for m in viz.check_figure(fig))
    plt.close(fig)


def test_save_never_overwrites(tmp_path):
    with viz.theme("editorial"):
        fig, ax = plt.subplots(figsize=(2, 2))
        ax.plot([0, 1], [0, 1])
        p1 = viz.save(fig, tmp_path / "f", data={"x": np.arange(3)}, caveats=["test"], formats=("png",), dpi=50)
        p2 = viz.save(fig, tmp_path / "f", formats=("png",), dpi=50)
    assert p1["png"].name == "f.png" and p2["png"].name == "f_v2.png"
    assert p1["caveats"].read_text().count("- test") == 1
    assert _free_stem(tmp_path / "f", [".png"]).name == "f_v3"
    plt.close(fig)


def test_save_refuses_bad_figure(tmp_path):
    fig, ax = plt.subplots(figsize=(2, 2))
    ax.text(0.5, 0.5, "aaaa"); ax.text(0.5, 0.5, "bbbb")
    with pytest.raises(viz.FigureQAError):
        viz.save(fig, tmp_path / "bad", formats=("png",), dpi=50)
    assert not (tmp_path / "bad.png").exists()
    plt.close(fig)


def test_theme_context_restores():
    before = matplotlib.rcParams["font.family"]
    with viz.theme("modern"):
        assert matplotlib.rcParams["axes.spines.top"] is False
    assert matplotlib.rcParams["font.family"] == before


def test_render_produces_both_themes(tmp_path):
    def plot():
        fig, ax = plt.subplots(figsize=(viz.width_in("single"), 2.0))
        ax.plot([0, 1], [1, 0])
        ax.set_xlabel("$x$")
        return fig
    out = viz.render(plot, stem=tmp_path / "fig", formats=("png",), dpi=50)
    assert set(out) == {"editorial", "modern"}
    for th, p in out.items():
        assert p["png"] == tmp_path / th / "fig.png" and p["png"].exists()
        assert f'"theme": "{th}"' in p["json"].read_text()


def test_hidden_axes_ignored_by_qa():
    with viz.theme("modern"):
        fig, axs = plt.subplots(1, 3, figsize=(viz.width_in("single"), 1.5), sharex=True)
        axs[1].set_visible(False); axs[2].set_visible(False)
        assert viz.check_figure(fig) == []
        plt.close(fig)
