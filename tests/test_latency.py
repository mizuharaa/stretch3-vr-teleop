import numpy as np
import pytest

from tools.latency import edges, latencies, main, read_pairs

DT = 1.0  # ms, sample period of the synthetic logs (1 kHz)


def photo_log(on_ms, delays_ms, width_ms=100.0, end_ms=None, noise=20.0, seed=0):
    """t (ms), led, photo: LED on for width_ms at each on_ms; photodiode sees each flash delays_ms later."""
    end_ms = end_ms or on_ms[-1] + max(d for d in delays_ms if d is not None) + 2 * width_ms
    t = np.arange(0.0, end_ms, DT)
    led = np.zeros_like(t)
    photo = np.full_like(t, 100.0)
    for on, d in zip(on_ms, delays_ms):
        led[(t >= on) & (t < on + width_ms)] = 1.0
        if d is not None:  # None = the headset never showed this flash
            photo[(t >= on + d) & (t < on + d + width_ms)] = 800.0
    photo += np.random.default_rng(seed).normal(0, noise, t.size)
    return t, led, photo


def run(on_ms, delays_ms, window=1000.0):
    t, led, photo = photo_log(on_ms, delays_ms)
    return latencies(edges(t, led), edges(t, photo), window)


def test_known_delay_is_recovered_within_one_sample():
    on = list(np.arange(20) * 1500.0 + 200.0)
    lat, unpaired, ambiguous = run(on, [87.3] * 20)
    assert len(lat) == 20 and unpaired == 0 and ambiguous == 0
    assert all(abs(x - 87.3) <= DT for x in lat)


def test_hysteresis_gives_one_edge_per_noisy_flash():
    t, led, photo = photo_log([200.0, 1700.0], [90.0, 90.0], noise=60.0)
    assert len(edges(t, photo)) == 2


def test_jittered_delays_give_the_right_median():
    rng = np.random.default_rng(1)
    d = list(rng.uniform(70, 130, 31))
    lat, _, _ = run(list(np.arange(31) * 1500.0 + 200.0), d)
    assert abs(np.median(lat) - np.median(d)) <= DT


def test_missing_edge_with_separated_flashes_is_unpaired_and_later_pairs_hold():
    on = list(np.arange(10) * 1500.0 + 200.0)
    d = [100.0] * 10
    d[3] = None
    lat, unpaired, ambiguous = run(on, d)
    assert (len(lat), unpaired, ambiguous) == (9, 1, 0)
    assert all(abs(x - 100.0) <= DT for x in lat)


def test_missing_edge_with_flashes_closer_than_window_is_ambiguous_not_misattributed():
    on = list(np.arange(10) * 400.0 + 200.0)  # 400 ms apart, window 1000 ms
    d = [100.0] * 10
    d[3] = None
    lat, unpaired, ambiguous = run(on, d)
    assert (len(lat), unpaired, ambiguous) == (8, 0, 2)  # the missed flash and the next one share an edge
    assert all(abs(x - 100.0) <= DT for x in lat)  # no 500 ms pairing with the next flash's edge


def test_a_photodiode_edge_is_never_used_twice():
    assert latencies([0.0, 500.0], [600.0], 1000.0) == ([], 0, 2)  # 600 could be either flash's
    assert latencies([0.0, 1500.0], [100.0], 2000.0) == ([100.0], 1, 0)


def test_edge_outside_the_window_is_unpaired():
    assert latencies([0.0], [1200.0], 1000.0) == ([], 1, 0)
    assert latencies([0.0], [], 1000.0) == ([], 1, 0)


def write(tmp_path, text):
    p = tmp_path / "f.csv"
    p.write_text(text)
    return p


def test_pairs_in_ms_and_frames(tmp_path):
    p = write(tmp_path, "source,headset\n1000,1087\n2000,2090\n")
    assert read_pairs(p, "ms", 240) == ([87.0, 90.0], 0)
    p = write(tmp_path, "source,headset\n10,31\n100,121\n")
    assert read_pairs(p, "frames", 240) == ([21 * 1000 / 240] * 2, 0)


def test_blank_headset_reading_counts_as_dropped(tmp_path):
    p = write(tmp_path, "source,headset\n1000,1087\n2000,\n")
    assert read_pairs(p, "ms", 240) == ([87.0], 1)


@pytest.mark.parametrize("bad", ["100,90", "1,2,3", "abc,5", ",5"])
def test_bad_pair_rows_raise_with_line_number(tmp_path, bad):
    p = write(tmp_path, f"source,headset\n1000,1087\n{bad}\n")
    with pytest.raises(ValueError, match="line 3"):
        read_pairs(p, "ms", 240)


def run_cli(tmp_path, capsys, t, led, photo):
    rows = "".join(f"{int(a * 1000)},{b:.0f},{c:.1f}\n" for a, b, c in zip(t, led, photo))
    main(["photodiode", str(write(tmp_path, "t_us,led,photo\n" + rows)), "--photo-min-swing", "300"])
    return capsys.readouterr().out


def test_photodiode_cli_reads_the_log_and_reports(tmp_path, capsys):
    out = run_cli(tmp_path, capsys, *photo_log([200.0, 1700.0, 3200.0], [95.0] * 3))
    assert "n 3" in out and "median 95.0 ms" in out and "unpaired 0  ambiguous 0" in out
    assert "1.000 ms" in out


def test_flat_noisy_photodiode_gives_no_edges_so_every_flash_is_unpaired(tmp_path, capsys):
    # dead video path: the photodiode sees only noise, which its own min/max would turn into edges
    log = photo_log([200.0, 1700.0, 3200.0], [None] * 3, end_ms=5000.0, noise=1.0)
    out = run_cli(tmp_path, capsys, *log)
    assert "n 0" in out and "unpaired 3  ambiguous 0" in out


def test_photodiode_log_with_bad_row_raises_with_line_number(tmp_path):
    p = write(tmp_path, "t_us,led,photo\n0,0,100\n1000,x,100\n")
    with pytest.raises(SystemExit, match="line 3"):
        main(["photodiode", str(p), "--photo-min-swing", "300"])


def test_photodiode_log_whose_clock_wraps_or_repeats_raises_with_line_number(tmp_path):
    # a 32-bit micros() counter wraps every 2^32 us; a wrapped log must not read as unpaired flashes
    p = write(tmp_path, "t_us,led,photo\n4294966000,0,100\n4294967000,1,100\n704,1,800\n")
    with pytest.raises(SystemExit, match="line 4"):
        main(["photodiode", str(p), "--photo-min-swing", "300"])
    p = write(tmp_path, "t_us,led,photo\n0,0,100\n1000,1,100\n1000,1,800\n")
    with pytest.raises(SystemExit, match="line 4"):
        main(["photodiode", str(p), "--photo-min-swing", "300"])


@pytest.mark.parametrize("bad", ["nan", "inf", "-inf"])
def test_non_finite_cells_raise_with_line_number(tmp_path, bad):
    p = write(tmp_path, f"t_us,led,photo\n0,0,100\n1000,0,{bad}\n")
    with pytest.raises(SystemExit, match="line 3"):
        main(["photodiode", str(p), "--photo-min-swing", "300"])
    p = write(tmp_path, f"source,headset\n1000,1087\n2000,{bad}\n")
    with pytest.raises(ValueError, match="line 3"):
        read_pairs(p, "ms", 240)
