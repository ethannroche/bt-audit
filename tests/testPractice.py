"""Independently check the downloadable practice pack and replay its documented commands."""

import csv
from decimal import localcontext
from fractions import Fraction
from io import BytesIO, StringIO
import json
from math import sqrt
import os
from pathlib import Path
import shlex
from statistics import mean, stdev
import subprocess
import sys
from unittest.mock import patch
from zipfile import ZIP_STORED, ZipFile

import pytest

from lab.practice import build_pack


ROOT = Path(__file__).resolve().parents[1]
CSV_NAMES = ('01 Concentrated Edge.csv', '02 Fee Drag.csv', '03 Clean Control.csv')
OPTIONAL_LINK = 'https://echelonterminal.com/prove/start?utm_source=bt-audit&utm_medium=practice&utm_campaign=analyst-lab'


def contents():
    with ZipFile(BytesIO(build_pack())) as archive:
        return {name: archive.read(name).decode('utf-8') for name in archive.namelist()}


def values(text):
    rows = list(csv.DictReader(StringIO(text)))
    return [row['date'] for row in rows], [Fraction(row['return']) * 10_000 for row in rows]


def ratio(points):
    return float(mean(points)) / stdev(points) * sqrt(252)


def reference_block(points, strongest):
    options = [(sum(points[start:start + 3]), start) for start in range(len(points) - 2)]
    total, start = (max if strongest else min)(options, key=lambda item: item[0])
    revised = points[:start] + [0, 0, 0] + points[start + 3:]
    return start + 1, start + 3, total, mean(revised), ratio(revised)


def run_commands(files, tmp_path):
    for name in CSV_NAMES:
        (tmp_path / name).write_text(files[name], encoding='utf-8')
    env = dict(os.environ, PYTHONPATH=str(ROOT / 'src'), PYTHONDONTWRITEBYTECODE='1')
    output = []
    for command in files['Exercises.md'].splitlines():
        if not command.startswith('bt-audit '):
            continue
        args = shlex.split(command)[1:]
        result = subprocess.run([sys.executable, '-m', 'bt_audit.cli', *args, '--json'], cwd=tmp_path,
                                env=env, capture_output=True, text=True)
        assert result.stdout, result.stderr
        report = json.loads(result.stdout)
        assert result.returncode == {'PASS': 0, 'WARN': 1, 'FAIL': 2}[report['grade']]
        output.append((args[0], report))
    return output


def test_archive_is_reproducible_local_and_contains_only_intended_files():
    expected = {*CSV_NAMES, 'Answer Key.md', 'Exercises.md', 'LICENSE', 'Optional Modeling Lab.md'}
    baseline = build_pack()
    with localcontext() as context, patch('socket.socket', side_effect=AssertionError('Unexpected network')):
        context.prec = 4
        assert build_pack() == baseline
    with ZipFile(BytesIO(baseline)) as archive:
        assert archive.testzip() is None
        assert archive.namelist() == sorted(expected)
        for entry in archive.infolist():
            assert entry.date_time == (1980, 1, 1, 0, 0, 0)
            assert entry.compress_type == ZIP_STORED
            assert not entry.is_dir()
    files = contents()
    assert files['LICENSE'] == (ROOT / 'LICENSE').read_text(encoding='utf-8')
    assert files['Optional Modeling Lab.md'].count(OPTIONAL_LINK) == 1
    assert all('http' not in files[name] for name in expected - {'Optional Modeling Lab.md'})
    for name in CSV_NAMES:
        dates, points = values(files[name])
        assert len(points) == len(set(dates)) == 20
        assert dates == sorted(dates)
        assert all(point.denominator == 1 for point in points)


def test_answer_key_sums_and_combined_stress_admit_independent_verification():
    files = contents()
    answer = files['Answer Key.md']
    dates, burst = values(files[CSV_NAMES[0]])
    _, fees = values(files[CSV_NAMES[1]])
    _, control = values(files[CSV_NAMES[2]])
    strong = reference_block(burst, strongest=True)
    weak = reference_block(burst, strongest=False)
    clean = reference_block(control, strongest=True)

    assert sum(burst) == 181 and mean(burst) == Fraction('9.05')
    assert strong[:4] == (9, 11, 253, Fraction('-3.60'))
    assert weak[:4] == (1, 3, -22, Fraction('10.15'))
    assert dates[strong[0] - 1] == '2026-02-12' and dates[strong[1] - 1] == '2026-02-16'
    assert mean(fees) / Fraction('0.50') == Fraction('8.4')
    assert mean(fees) / Fraction('0.75') == Fraction('5.6')
    fees_at_twelve = mean(fees) - 12 * Fraction('0.50')
    assert fees_at_twelve == Fraction('-1.80')
    assert clean[:4] == (2, 4, 39, Fraction('5.55'))
    clean_cost = 15 * Fraction('0.40')
    assert mean(control) - clean_cost == Fraction('1.50')
    assert clean[3] - clean_cost == Fraction('-0.45')

    for literal in ('+9.05 bps/day', '-3.60', '+10.15', '8.4 bps per unit traded', '5.6 bps per unit traded',
                    '+5.55 bps/day', '+1.50', '-0.45 bps/day'):
        assert literal in answer
    for independently_computed in (ratio(burst), strong[4], weak[4], ratio(fees), ratio(control), clean[4]):
        assert f'{independently_computed:+.3f}' in answer


def test_documented_commands_reproduce_the_key_with_the_actual_cli(tmp_path):
    files = contents()
    answers = run_commands(files, tmp_path)
    assert [name for name, _ in answers] == [CSV_NAMES[0], CSV_NAMES[1], CSV_NAMES[1], CSV_NAMES[2]]
    for index, (name, report) in enumerate(answers):
        dates, points = values(files[name])
        assert report['periods'] == len(points)
        assert report['sharpe_annual'] == pytest.approx(ratio(points))
        if index in (0, 3):
            scenario = report['scenarios']['concentration']
            assert scenario['metric'] == ('information ratio' if index == 0 else 'Sharpe')
            assert scenario['positive_mean_depends_on_strongest_window'] == (index == 0)
            for which, strongest in (('strongest_neutralized', True), ('weakest_neutralized', False)):
                actual = scenario[which]
                first, last, block_sum, period_mean, annual_ratio = reference_block(points, strongest)
                assert (actual['start_period'], actual['end_period']) == (first, last)
                assert actual['start_date'].startswith(dates[first - 1])
                assert actual['end_date'].startswith(dates[last - 1])
                assert actual['window_return_sum'] * 10_000 == pytest.approx(float(block_sum))
                assert actual['mean_per_period'] * 10_000 == pytest.approx(float(period_mean))
                assert actual['annualized_ratio'] == pytest.approx(annual_ratio)
        if index != 0:
            actual_costs = report['scenarios']['cost']
            turnover = Fraction(str(actual_costs['turnover']))
            assert actual_costs['breakeven_bps'] == pytest.approx(float(mean(points) / turnover))
            for cost, computed in zip(actual_costs['bps_grid'], actual_costs['sharpe_annual'], strict=True):
                independent_net = [point - Fraction(str(cost)) * turnover for point in points]
                expected = ratio(independent_net)
                assert computed == pytest.approx(expected, abs=1e-12)
                assert f'{expected:+.3f}' in files['Answer Key.md']
