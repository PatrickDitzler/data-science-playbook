import itertools
from datetime import date

from dskit.data import github_issues

REPORTER_BODY = """Type: <b>Bug</b>

The terminal freezes when I paste a long command. Thanks @someone-else for the tip.
See https://example.com/log for more.

```
Traceback: secret stack
```

VS Code version: Code 1.99.0
OS version: Windows_NT x64
<details><summary>System Info</summary>
|Item|Value|
</details>
"""


def test_clean_issue_keeps_only_the_written_text():
    text = github_issues.clean_issue("Terminal freezes", REPORTER_BODY)
    assert text.startswith("Terminal freezes. The terminal freezes when I paste a long command.")
    for gone in ("@someone", "https://", "Traceback", "VS Code version", "Type:", "System Info"):
        assert gone not in text


def test_clean_issue_handles_an_empty_body_and_caps_length():
    assert github_issues.clean_issue("Only a title", None) == "Only a title."
    assert len(github_issues.clean_issue("t", "word " * 1000, max_chars=100)) == 100


def test_issue_kind_uses_the_reporter_choice_then_labels():
    assert github_issues.issue_kind(REPORTER_BODY, []) == "bug"
    assert github_issues.issue_kind("Type: <b>Feature Request</b>", ["bug"]) == "feature request"
    assert github_issues.issue_kind("free text", ["feature-request"]) == "feature request"
    assert github_issues.issue_kind("free text", ["info-needed"]) == "other"


def test_mostly_latin():
    assert github_issues.mostly_latin("Copy and paste is broken")
    assert not github_issues.mostly_latin("复制粘贴不起作用 copy")
    assert not github_issues.mostly_latin("123 456")


def test_windows_cover_every_day_of_each_month_once():
    spans = list(github_issues.windows(date(2025, 12, 1), months=3))
    assert spans[0][0] == date(2025, 12, 1)
    assert spans[-1][1] == date(2026, 2, 28)
    for (_, end), (start, _) in itertools.pairwise(spans):
        assert (start - end).days == 1


def test_clean_issue_removes_personal_details():
    body = (
        "Mail me at ann.lee@example.com. Fails to open D:\\Users\\annlee\\Desktop\\a.txt and "
        "/home/annlee/proj/b.py and file:///d%3A/x/y.txt. Ask @annlee.\n"
        "    at Object.run (/home/annlee/x.js:1:2)\n"
        "Nothing else changed. Kind regards, Ann Lee"
    )
    text = github_issues.clean_issue("Crash for ann@example.org", body)
    for gone in ("ann.lee@", "ann@example", "annlee", "file:", "Ann Lee", "Object.run"):
        assert gone not in text
    assert "Nothing else changed." in text


def test_tidy_removes_account_names_and_network_addresses():
    text = github_issues.tidy(
        "Model unavailable. - GitHub Account: jdoe-42 Username: jane.doe "
        "Personal account: jd77 Used only by GitLens. DNS ipv4 Lookup: 140.82.121.5 (6 ms) "
        "DNS ipv6 Lookup: ::ffff:140.82.121.5 and fe80::1ff:fe23:4567:890a "
        "2001:db8:85a3:0:0:8a2e:370:7334 MAC 00:1A:2b:3c:4D:5e or 00-1a-2b-3c-4d-5e. "
        "Logged at 09:31:22.318 in VS Code 1.108.0."
    )
    for gone in (
        "jdoe",
        "jane.doe",
        "jd77",
        "140.82",
        "ffff",
        "fe80",
        "2001:db8",
        "00:1A",
        "00-1a",
    ):
        assert gone not in text
    for kept in ("GitHub Account:", "Username:", "Used only by GitLens", "09:31:22", "1.108.0"):
        assert kept in text


def test_clean_issue_removes_account_names_in_the_body():
    text = github_issues.clean_issue("Fetch fails", "Auth: ok Username: someone123 Proxy: none")
    assert "someone123" not in text
    assert "Proxy: none" in text


def test_tidy_cuts_form_text_and_codes():
    text = github_issues.tidy(
        "Agent fails. Copilot Request id: e5eec1b5-0b42-43bb-af70-e2cf66e43d3b commit "
        "6bab64e2d12b04d04c0d99c27ff166023efd1dda - Copilot Chat Extension Version: 0.38.1"
    )
    assert text == "Agent fails. Copilot Request id: commit"


def test_tidy_turns_long_dashes_into_commas():
    dash = chr(0x2014)
    assert (
        github_issues.tidy(f"Agent Host {dash} commits are wrong")
        == "Agent Host, commits are wrong"
    )


def test_tidy_removes_logged_in_names_and_whole_mapped_ip_addresses():
    text = github_issues.tidy(
        "[info] Logged in as SFazeem [info] Got Copilot token for SFazeem. signed in as noobix. "
        "My new GitHub ID: [anita-k8](. DNS ipv6 Lookup: ::ffff:140.82.121.5 (20 ms) in 1.108.0"
    )
    for gone in ("SFazeem", "noobix", "anita-k8", ".82.121.5", "121.5"):
        assert gone not in text
    for kept in ("Logged in as", "GitHub ID:", "DNS ipv6 Lookup:", "(20 ms)", "1.108.0"):
        assert kept in text
