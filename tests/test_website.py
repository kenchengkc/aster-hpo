"""Check the website's figures, numbers, links and example against the repository."""

import gzip
import json
import re
import statistics
import subprocess
import sys
from html.parser import HTMLParser
from pathlib import Path

import pytest

import aster_hpo
from aster_hpo import Float, FullBudget, ReplicationRace, Study, sample_configs
from examples.noisy_quadratic import objective
from scripts.render_website_evidence import load_race, load_workflow, outputs

ROOT = Path(__file__).resolve().parents[1]
WEBSITE = ROOT / "website"
EVIDENCE = ROOT / "docs/evidence"
PAGES = {
    "/" + "".join(f"{part}/" for part in path.parent.relative_to(WEBSITE).parts): path
    for path in WEBSITE.rglob("index.html")
}


class Page(HTMLParser):
    def __init__(self, path):
        super().__init__()
        self.html = path.read_text(encoding="utf-8")
        self.ids, self.links, self.words, self.skip = [], [], [], None
        self.feed(self.html)
        self.text = " ".join("".join(self.words).split())

    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        if tag in ("script", "style"):
            self.skip = tag
        if "id" in attrs:
            self.ids.append(attrs["id"])
        self.links += [attrs[name] for name in ("href", "src") if name in attrs]
        if tag in ("td", "th", "tr", "p", "li", "br", "div", "h1", "h2", "h3"):
            self.words.append(" ")

    def handle_endtag(self, tag):
        if tag == self.skip:
            self.skip = None

    def handle_data(self, data):
        if not self.skip:
            self.words.append(data)


@pytest.fixture(scope="module")
def pages():
    return {url: Page(path) for url, path in PAGES.items()}


def read(path):
    return json.loads((EVIDENCE / path).read_text(encoding="utf-8"))


def signed(value, digits):
    return f"{value:.{digits}f}".replace("-", "−")


def test_generated_figures_match_the_saved_records():
    for path, content in outputs().items():
        assert path.read_text(encoding="utf-8") == content, (
            f"{path.relative_to(ROOT)} is stale. Run python scripts/render_website_evidence.py"
        )


def test_current_library_reproduces_the_race_figure():
    race, raced, complete = load_race()
    configs = sample_configs({"x": Float(-2, 2)}, count=16, seed=17)
    for scheduler, saved in ((ReplicationRace(), raced), (FullBudget(27), complete)):
        result = Study(configs, scheduler=scheduler, workers=1, seed=17).optimize(objective)
        assert result.best_trial.id == race["best_trial_id"] == 0
        for trial in result.trials:
            assert trial.losses == pytest.approx(saved[trial.id], rel=1e-12, abs=1e-12)
    # The caption says the winner is also the best candidate without noise.
    assert min(range(16), key=lambda i: (configs[i]["x"] - 0.25) ** 2) == 0
    # The page describes the rule as "worse by more than twice the standard error".
    for decision in race["decisions"]:
        worse = decision["mean_difference"] > 2 * decision["standard_error"]
        assert (decision["action"] == "prune") == worse
        assert decision["tolerance"] == 0


def test_home_page_numbers(pages):
    text = pages["/"].text
    race, raced, complete = load_race()
    used, total = (sum(map(len, rows.values())) for rows in (raced, complete))
    assert f"{used} of {total} runs, same winner" in text
    assert f"the {used}-run search shown above" in text
    assert "Check at 3 and 9 runs" in text and "finish all 27 runs" in text
    assert race["metadata"]["scheduler_parameters"]["checkpoints"] == [3, 9, 27]

    (small, large), series = load_workflow()
    seconds = {name: (a, b) for name, a, b in series}
    assert min(seconds, key=lambda name: seconds[name][0]) == "4 CPU workers"
    assert min(seconds, key=lambda name: seconds[name][1]) == "Optimized CUDA"
    control = {
        group["workload"]: group["workflow_speedup"]["median"]
        for group in read("cuda-launch-2026-11-04/summary.json")["cpu_four_worker_control"]
    }
    assert (
        f"Four CPU workers were faster at {small} training paths per batch. "
        f"The A100 was faster at {large:,}." in text
    )
    assert f"optimized CUDA was {control['scaled']:.2f}× faster than four CPU workers" in text

    m5 = cpu_training("large")["seconds"]
    assert (
        f"{m5['numpy']:.3f} s on the larger workload with NumPy, {m5['numpy_reuse']:.3f} s with "
        f"reused arrays and {m5['native']:.3f} s with C++" in text
    )
    dropped = diagnostics()["near_ties", "race"]["optimum_pruned_runs"]
    assert f"dropped a true best candidate in {dropped} of 20 searches" in text


def cpu_training(size):
    summary = read(f"cpu-training-2026-11-28/{size}/summary.json")
    seconds = {
        backend: statistics.median(
            run["workflow_seconds"] for run in summary["runs"] if run["backend"] == backend
        )
        for backend in ("numpy", "numpy_reuse", "native")
    }
    (speedup,) = (
        pair["workflow_speedup"]
        for pair in summary["comparisons"]
        if (pair["reference"], pair["candidate"]) == ("numpy", "native")
    )
    return {"seconds": seconds, "speedup": speedup}


def diagnostics():
    return {
        (group["case"], group["method"]): group
        for group in read("cpu-2026-09-24/diagnostic-summary.json")["groups"]
        if group["shared"] and group["order"] == "forward"
    }


def test_cpu_study_numbers(pages):
    text = pages["/studies/cpu/"].text
    methods = read("cpu-2026-09-24/summary.json")["methods"]
    for name, method, workers in (
        ("Full budget", "serial_full", 1),
        ("Full budget", "parallel_full", 4),
        ("Stopping ASHA", "asha", 4),
        ("Replication race", "race", 4),
    ):
        row = methods[method]
        assert (
            f"{name} {workers} {row['mean_replications']:.2f} "
            f"{row['median_search_wall_seconds']:.3f} s" in text
        )
        assert f"one mean audited squared hedging error, {row['mean_audited_loss']:.9f}" in text
    race = methods["race"]
    saved = 1 - race["mean_replications"] / methods["parallel_full"]["mean_replications"]
    for url in ("/studies/cpu/", "/studies/"):
        assert (
            f"Racing matched the full search’s winner for each of {race['runs']} seeds "
            f"with {saved:.1%} fewer training runs" in pages[url].text
        )
    low, high = race["speedup_bootstrap_95_interval"]
    assert f"{race['median_speedup']:.2f}× faster" in text
    assert f"[{low:.3f}, {high:.3f}]" in text

    groups = diagnostics()
    for name, case in (
        ("Additive", "additive"),
        ("Unequal variance", "heteroscedastic"),
        ("Heavy tails", "heavy_tail"),
        ("Near ties", "near_ties"),
    ):
        full, raced = groups[case, "full_budget"], groups[case, "race"]
        assert (
            f"{name} {full['mean_pool_regret']:.6f} {raced['mean_pool_regret']:.6f} "
            f"{raced['mean_replications']:.1f} {raced['optimum_pruned_runs']} of {raced['runs']}"
            in text
        )
    for paths, size in (("128 / 2,048", "small"), ("4,096 / 32,768", "large")):
        study = cpu_training(size)
        times = " ".join(f"{value:.3f} s" for value in study["seconds"].values())
        ratio = study["speedup"]
        assert (
            f"{paths} {times} {ratio['median']:.2f}× "
            f"({ratio['minimum']:.2f} to {ratio['maximum']:.2f}×)" in text
        )


def test_repeated_search_times_match_the_archive(pages):
    from benchmarks.persistent_workflow import summarize

    folder = "persistent-2026-12-31"
    with gzip.open(EVIDENCE / folder / "records.json.gz", "rt") as handle:
        records = json.load(handle)
    protocol = read(f"{folder}/manifest.json")["protocol"]
    summary = summarize(records, protocol)
    assert summary == read(f"{folder}/summary.json")

    text = pages["/studies/cuda/"].text
    timings = {}
    for record in records:
        job = record["job"]
        key = job["workload"], job["mode"], job["backend"], job["workers"]
        timings.setdefault(key, []).append(record["timings"]["whole_sequence_seconds"])
    columns = (
        ("reused_pool", "native", 4),
        ("fresh_pool", "cuda", 1),
        ("reused_pool", "cuda", 1),
        ("direct", "cuda", 1),
    )
    for workload, paths in (("tiny", "128 / 2,048"), ("scaled", "4,096 / 32,768")):
        cells = [statistics.median(timings[workload, *column]) for column in columns]
        assert paths + " " + " ".join(f"{seconds:.3f}" for seconds in cells) in text
        (reuse,) = (
            pair
            for pair in summary["comparisons"]
            if pair["workload"] == workload
            and pair["reference"] == "fresh_pool-cuda-w1"
            and pair["candidate"] == "reused_pool-cuda-w1"
        )
        assert f"{reuse['whole_sequence_speedup']['median']:.2f}× faster" in text


def test_cuda_study_numbers(pages):
    text = pages["/studies/cuda/"].text
    summary = read("cuda-launch-2026-11-04/summary.json")
    _, series = load_workflow()
    by_name = {name: values for name, *values in series}
    order = ("1 CPU worker", "4 CPU workers", "Original CUDA", "Optimized CUDA")
    for column, paths in enumerate(("128 / 2,048", "4,096 / 32,768")):
        row = " ".join(f"{by_name[name][column]:.3f}" for name in order)
        assert f"{paths} {row}" in text

    def group(category, workload):
        (found,) = (
            item
            for item in summary[category]
            if item["workload"] == workload and item["scheduler"] == "full"
        )
        return found

    one, four = group("full_budget", "scaled"), group("cpu_four_worker_control", "scaled")
    small = group("full_budget", "tiny")
    assert (
        f"{one['workflow_speedup']['median']:.2f}× faster than one CPU worker and "
        f"{four['workflow_speedup']['median']:.2f}× faster than four" in text
    )
    assert (
        f"{small['cuda_process_seconds']['median']:.3f} s against "
        f"{small['numpy_process_seconds']['median']:.3f} s" in text
    )
    assert (
        f"{one['numpy_process_seconds']['median']:.3f} s with one CPU worker, "
        f"{four['numpy_process_seconds']['median']:.3f} s with four and "
        f"{one['cuda_process_seconds']['median']:.3f} s with optimized CUDA" in text
    )
    assert (
        f"become {one['process_speedup']['median']:.2f}× and "
        f"{four['process_speedup']['median']:.2f}×" in text
    )
    kernels = {
        (item["shape"], item["implementation"]): item
        for item in read("cuda-launch-2026-11-04/profiles-summary.json")["profiles"]
    }
    for paths, shape, workload in (("128", "small", "tiny"), ("4,096", "scaled", "scaled")):
        eager, fused = kernels[shape, "eager"], kernels[shape, "optimized"]
        speedup = group("cuda_optimization", workload)["workflow_speedup"]["median"]
        assert (
            f"{paths} {eager['kernel_executions']:,} {fused['kernel_executions']:,} {speedup:.2f}×"
            in text
        )
    before, after = (kernels["small", name]["kernel_executions"] for name in ("eager", "optimized"))
    saved = 1 - after / before
    assert f"by {saved:.1%}" in text
    validation = read("cuda-launch-2026-11-04/validation.json")
    assert (
        f"All {validation['search_observations']} search runs and "
        f"{validation['audit_observations']} audit runs succeeded" in text
    )


def test_model_selection_numbers(pages):
    text = pages["/studies/model-selection/"].text
    synthetic = read("matched/synthetic/summary.json")
    near = synthetic["near_ties"]
    saved = 1 - near["paired"]["mean_loss"] / near["uniform"]["mean_loss"]
    for url in ("/studies/model-selection/", "/studies/"):
        assert (
            f"With near ties and shared scenarios, paired selection reduced mean regret "
            f"by {saved:.1%} versus an even split of runs" in pages[url].text
        )
    fewer = near["uniform"]["above_epsilon"] - near["paired"]["above_epsilon"]
    assert f"missed the target {fewer} fewer times" in text
    for name, case in (
        ("Near ties", "near_ties"),
        ("Shifted optimum", "shifted"),
        ("Shifted optimum, independent scenarios", "shifted_independent"),
    ):
        result = synthetic[case]["paired"]["vs_uniform"]
        low, high = (signed(value, 5) for value in result["interval95"])
        assert (
            f"{name} {signed(result['mean_difference'], 5)} [{low}, {high}] "
            f"{result['wins']} / {result['ties']} / {result['losses']}" in text
        )
    ties = []
    for name, suite in (("Broad", "hedging"), ("Narrow", "hedging_local")):
        study = read(f"matched/{suite}/summary.json")[suite]
        result = study["paired"]["vs_uniform"]
        low, high = (signed(value * 1e6, 3) for value in result["interval95"])
        assert (
            f"{name} {study['uniform']['mean_loss'] * 1e6:.3f} "
            f"{study['paired']['mean_loss'] * 1e6:.3f} "
            f"{signed(result['mean_difference'] * 1e6, 3)} [{low}, {high}]" in text
        )
        ties.append(result["ties"])
    assert f"{ties[0]} of 192 broad searches and {ties[1]} of 192 searches" in text


def test_internal_links_and_anchors_resolve(pages):
    for url, page in pages.items():
        assert len(page.ids) == len(set(page.ids)), f"{url} repeats an id"
        for link in page.links:
            if link.startswith(("http", "/_vercel/")):
                source = re.fullmatch(
                    r"https://github\.com/kenchengkc/aster-hpo/(?:blob|tree)/main/(.+)", link
                )
                assert not source or (ROOT / source[1]).exists(), f"{url} links to {link}"
                continue
            path, _, anchor = link.split("?")[0].partition("#")
            path = path or url
            if path.endswith("/"):
                assert path in pages, f"{url} links to {link}"
                assert not anchor or anchor in pages[path].ids, f"{url} links to {link}"
            else:
                assert (WEBSITE / path.lstrip("/")).is_file(), f"{url} links to {link}"


def test_links_to_the_old_home_page_still_work(pages):
    home = pages["/"]
    moved = json.loads(re.search(r"const moved = (\{.*?\});", home.html, re.S)[1])
    for target in moved.values():
        path, _, anchor = target.partition("#")
        assert not anchor or anchor in pages[path].ids
    old = "overview features evidence selection architecture quickstart roadmap".split()
    for anchor in [*old, "overview-title", "cpu-title", "cuda-title", "pending-title"]:
        assert anchor in moved or anchor in home.ids
    assert moved["evidence"] == "/studies/"
    # Files that kencheng.me and the archived reports link to directly.
    for path in (
        "assets/full-budget.svg",
        "assets/replication-race.svg",
        "evidence/cuda-launch-2026-11-04/report.txt",
        "evidence/smoke/summary.json",
        "evidence/worker-pools.txt",
        "evidence/persistent-benchmark.txt",
    ):
        assert (WEBSITE / path).is_file()


def test_pages_share_navigation_and_plain_copy(pages):
    shared = set()
    for page in pages.values():
        header = re.search(r'<header class="site-header">.*?</header>', page.html, re.S)[0]
        footer = re.search(r'<footer class="site-footer">.*?</footer>', page.html, re.S)[0]
        shared.add(re.sub(r' aria-current="\w+"', "", header + footer))
        assert "—" not in page.text
        assert "pip install aster-hpo" not in page.text
    assert len(shared) == 1
    assert f"aster {'.'.join(aster_hpo.__version__.split('.')[:2])}" in pages["/"].text


def test_published_example_matches_the_readme_and_runs(tmp_path):
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    home = (WEBSITE / "index.html").read_text(encoding="utf-8")

    def block(name):
        code = re.search(rf'<code id="{name}">(.*?)</code>', home, re.S)[1]
        return re.sub(r"</?[bi]>", "", code)

    example = block("example")
    assert f"```python\n{example}\n```" in readme
    assert f"```bash\n{block('install-command')}\n```" in readme
    script = tmp_path / "search.py"
    script.write_text(example, encoding="utf-8")
    run = subprocess.run(
        [sys.executable, script], capture_output=True, text=True, check=True, timeout=60
    )
    assert run.stdout.startswith("{'x': 0.0879")
