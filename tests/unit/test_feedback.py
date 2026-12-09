import json
from datetime import datetime

import pytest

import feedback
from feedback import (
    FEEDBACK_MAX_LENGTH,
    TAIWAN_TIMEZONE,
    build_record,
    feedbacks_filename,
    save_feedback,
)

NOW = datetime(2026, 11, 17, 9, 5, 3, 7000, tzinfo=TAIWAN_TIMEZONE)


class FakeDatetime(datetime):
    current = NOW

    @classmethod
    def now(cls, tz=None):
        return cls.current


@pytest.fixture
def feedbacks_path(tmp_path, monkeypatch):
    path = tmp_path / 'feedbacks'
    monkeypatch.setattr(feedback, 'FEEDBACKS_PATH', str(path))
    monkeypatch.setattr(feedback, 'datetime', FakeDatetime)
    FakeDatetime.current = NOW
    return path


def read_lines(path):
    lines = []
    for line in path.read_text(encoding='utf-8').splitlines():
        lines.append(json.loads(line))
    return lines


def test_feedbacks_filename_is_monthly():
    assert feedbacks_filename('mt', NOW) == 'mt-202611.jsonl'
    assert feedbacks_filename('asr-kaldi', NOW) == 'asr-kaldi-202611.jsonl'


def test_save_feedback_writes_one_json_line(feedbacks_path):
    save_feedback(
        'mt', '南勢阿美語', '我們以前的生活', 'sosowalen', '需修改', '  建議  ',
        option='華翻族',
    )
    assert read_lines(feedbacks_path / 'mt-202611.jsonl') == [{
        'service': 'mt',
        'option': '華翻族',
        'language': '南勢阿美語',
        'input': '我們以前的生活',
        'output': 'sosowalen',
        'rate': '需修改',
        'feedback': '建議',
        'time': '2026-11-17 09:05:03',
    }]


def test_save_feedback_appends_to_same_month_and_keeps_chinese(feedbacks_path):
    save_feedback('mt', '南勢阿美語', 'a', 'b', '可用', '', option='族翻華')
    save_feedback('mt', '萬大泰雅語', 'c', 'd', '我不確定', None, option='華翻族')
    tong = feedbacks_path / 'mt-202611.jsonl'
    lines = read_lines(tong)
    assert len(lines) == 2
    assert lines[1]['language'] == '萬大泰雅語'
    assert lines[1]['feedback'] == ''
    assert '泰雅' in tong.read_text(encoding='utf-8')


def test_save_feedback_starts_new_file_next_month(feedbacks_path):
    FakeDatetime.current = datetime(2026, 11, 30, 23, 59, 59, tzinfo=TAIWAN_TIMEZONE)
    save_feedback('mt', '鄒語', 'a', 'b', '可用', '', option='族翻華')
    FakeDatetime.current = datetime(2026, 12, 1, 0, 0, 0, tzinfo=TAIWAN_TIMEZONE)
    save_feedback('mt', '鄒語', 'c', 'd', '可用', '', option='族翻華')
    assert sorted(p.name for p in feedbacks_path.iterdir()) == [
        'mt-202611.jsonl', 'mt-202612.jsonl']
    assert read_lines(feedbacks_path / 'mt-202612.jsonl')[0]['time'] == '2026-12-01 00:00:00'


def test_option_defaults_to_empty(feedbacks_path):
    record = save_feedback('asr-kaldi', '鄒語', 'a', 'b', '可用', '')
    assert record['option'] == ''


def test_feedback_length_limit():
    assert build_record('mt', '鄒語', 'a', 'b', '需修改', '字' * FEEDBACK_MAX_LENGTH, '', NOW)
    with pytest.raises(ValueError):
        build_record('mt', '鄒語', 'a', 'b', '需修改', '字' * (FEEDBACK_MAX_LENGTH + 1), '', NOW)
