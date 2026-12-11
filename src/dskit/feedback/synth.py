"""Make an invented world of feedback: six tools' exports on disk, and the truth kept apart.

Part of the feedback context experiment, a work in progress: the formats here may change
without notice. Everything is invented. The company is Quillmere, which sells a planning
app with boards, timelines, and reports. Its customers, staff, and tools are made up,
and every web address and email ends in ``.example``, a name kept for examples.

:func:`generate` writes two folders under ``out_dir``:

* ``exports/``: what each tool would let you download. A help desk (JSON pages of
  tickets), a feedback board (JSON posts with comments), a team chat channel (one JSON
  file per day), a call recorder (a JSON file and a WebVTT transcript per call),
  customer interviews (one text file each), and a survey (CSV). Also ``accounts.csv``,
  the customer list, and ``releases.csv``, the release dates.
* ``truth/``: what the readers must never see. ``taxonomy.csv`` is the hidden list of
  themes, categories, and subcategories. ``labels.jsonl`` holds, for each item, its
  true path, a second path when it raises two issues, the item it nearly duplicates,
  the exact sentences that carry the signal, and the kinds of noise planted in it.

The text comes from phrase banks: each subcategory has its own objects, problems, and
requests, and a sentence is put together from one of several templates, so an issue is
not given away by one fixed sentence. Invented text is still far more regular than
what real people write.
"""

from __future__ import annotations

import csv
import json
import random
from datetime import UTC, date, datetime, timedelta
from pathlib import Path

#: theme > category > subcategory | objects | problems | requests; ";" between phrases
BANK = """
Planning > Boards > card drag | card; task card; board card | jumps back to its old column when I drag it; lands in the wrong lane after a drop; cannot be dragged at all on a touch screen | let us drag several cards at once; let us move a card to another board without copying it
Planning > Boards > column limits | column; board column; lane | ignores the work-in-progress limit we set; shows the wrong count of cards; lets people add cards past the limit with no warning | let us set a limit for each lane; warn the team when a lane is over its limit
Planning > Boards > board templates | board template; template; starter board | drops the custom fields when a board is made from it; copies old due dates into the new board; does not show up in the template list | let us share our own templates across teams; let us pick which parts of a template to copy
Planning > Timelines > timeline zoom | timeline; timeline view; Gantt view | resets the zoom level every time I scroll; jumps back to today when I change the zoom; shows bars in the wrong week after zooming | remember the zoom level for each person; let us zoom to a quarter in one click
Planning > Timelines > dependencies | dependency; task link; blocking link | does not move the later task when the first one slips; draws an arrow to the wrong task; disappears after I rename a task | let us add a lag of a few days to a dependency; warn us when a dependency makes a date impossible
Planning > Timelines > milestones | milestone; milestone marker; release marker | shows a day earlier than the date I set; cannot be edited by members, only by admins; vanishes from the timeline when a filter is on | let us color milestones by team; send a reminder a week before a milestone
Planning > Recurring tasks > repeat rules | recurring task; repeat rule; repeating task | creates two copies on the first of the month; stops repeating after the clocks change; skips weekends even when told not to | let a task repeat on the last working day of the month; let us end a repeat after a set number of times
Planning > Recurring tasks > task reminders | reminder; due date reminder; task reminder | arrives a day late; goes to people who are no longer on the task; fires at midnight instead of the time I picked | let each person pick their reminder time; add a snooze button to reminders
Planning > Recurring tasks > checklists | checklist; checklist item; subtask list | loses its ticks when the task is copied; shows the wrong percent done; cannot be reordered | let us turn a checklist item into its own task; let us reuse a checklist on many tasks
Collaboration > Comments > mentions | mention; at-mention; name tag | does not notify the person I tag; suggests people who left the workspace; breaks when the name has an accent | let us mention a whole team at once; show who has seen a mention
Collaboration > Comments > comment editing | comment; comment box; reply box | loses my text if I switch tabs; cannot be edited after five minutes; shows its edit history to guests | let us pin an important comment; let us format code in comments
Collaboration > Comments > attachments | attachment; uploaded file; file preview | fails to upload when it is over 20 MB; shows a blank page for PDF files; downloads with a random file name | let us attach files from cloud storage; show a preview for spreadsheets
Collaboration > Notifications > email digests | daily digest; email digest; summary email | arrives twice each morning; lists tasks from boards I left; goes to spam for most of our team | let us choose a weekly digest instead of a daily one; let us pick which boards go in the digest
Collaboration > Notifications > push alerts | push notification; mobile alert; phone notification | keeps coming after I turn it off; shows up hours late; opens the wrong task when tapped | add quiet hours for notifications; let us mute one board on the phone
Collaboration > Notifications > notification settings | notification settings page; alert settings page; settings page | does not save my changes; resets to the defaults after an update; is hard to find in the menu | let admins set default alerts for the whole team; let us copy settings from one person to another
Collaboration > Sharing > guest access | guest link; guest account; outside guest | can see boards it was never invited to; expires after one day without warning; cannot open attachments | let guests comment without an account; let us set an end date for guest access
Collaboration > Sharing > permissions | permission; board role; access level | lets viewers move cards; is not copied when a board is duplicated; shows editors the admin menu | add a role that can comment but not edit; let us set permissions for a whole folder
Collaboration > Sharing > public links | public link; shared link; read-only link | still works after I turn sharing off; shows a login page to people outside the company; shows private comments | let us protect a public link with a password; show how many people opened a shared link
Data and reports > Exports > CSV export | CSV export; spreadsheet export; export file | cuts off long descriptions; puts dates in the wrong format; breaks the columns when a title has a comma | let us pick the columns in an export; schedule an export every week
Data and reports > Exports > PDF export | PDF export; printed board; PDF report | cuts the timeline at the page edge; leaves out the comments; takes minutes to make for a large board | let us add our logo to PDF reports; let us export the timeline on one page
Data and reports > Exports > full backups | workspace backup; full export; backup file | never finishes for our workspace; is missing the attachments; cannot be loaded back in | let admins schedule a backup every night; let us restore a single board from a backup
Data and reports > Dashboards > charts | burndown chart; chart; workload chart | shows zero for last week; counts archived tasks; does not load on the dashboard | add a cumulative flow chart; let us filter a chart by label
Data and reports > Dashboards > dashboard sharing | dashboard; shared dashboard; team dashboard | shows different numbers to different people; is blank for guests; loses its layout after a refresh | let us send a dashboard by email every Monday; let us embed a dashboard in our wiki
Data and reports > Dashboards > time tracking | time report; timesheet; hours log | adds up the hours wrong; counts time logged on subtasks twice; cannot be filtered by person | let us export timesheets by client; add a timer that runs in the background
Data and reports > Imports > spreadsheet import | spreadsheet import; CSV import; import wizard | puts all the tasks in one column; fails on files with more than 1,000 rows; drops the due dates | let us match columns during an import; save an import setup to reuse
Data and reports > Imports > tool migration | migration tool; importer for our old tool; move from another tool | loses the comments on every task; stops halfway with no error; creates duplicate users | let us import from more tools; show a report of what did not come across
Data and reports > Imports > bulk edit | bulk edit; multi-select; bulk update | changes only the first 50 tasks; cannot be undone; sets the wrong assignee | let us shift due dates by a number of days in bulk; let us move tasks between boards in bulk
Account and billing > Sign-in > single sign-on | single sign-on; SSO login; company login | sends people to a blank page; logs everyone out each hour; does not work for new hires | let us require SSO for all members; support more identity providers
Account and billing > Sign-in > two-step login | two-step code; login code; verification code | never arrives by text message; is rejected as expired right away; is asked for again on every page | let us use an authenticator app; let admins reset two-step login for a member
Account and billing > Sign-in > password reset | password reset email; reset link; password reset | does not arrive; says the link is not valid; sends me back to the login page in a loop | let admins send a reset link; make the reset link last longer
Account and billing > Invoices > invoice details | invoice; monthly invoice; receipt | shows the wrong company name; is missing our tax number; charges tax we do not owe | let us add a purchase order number to invoices; send invoices to a second email
Account and billing > Invoices > payment failures | card payment; payment; renewal charge | fails even though the card works elsewhere; was taken twice; locks the account the same day it fails | let us pay by bank transfer; give us a few days before locking the account after a failed payment
Account and billing > Invoices > refunds | refund; credit; refund request | has not come through after three weeks; was for the wrong amount; went to an old card | show the status of a refund on the billing page; let us take a credit instead of a refund
Account and billing > Plans and seats > seat counts | seat count; member count; license count | counts people who were removed; charges for guests; does not drop when someone leaves | let us remove unused seats in one step; warn us before we go over our seats
Account and billing > Plans and seats > plan changes | plan upgrade; plan change; downgrade | charges the full price instead of the difference; removes features before the period ends; is not shown on the invoice | let us try a higher plan for two weeks; let us switch to yearly billing in the middle of the year
Account and billing > Plans and seats > discounts | discount code; nonprofit discount; education discount | is not applied at checkout; disappears at renewal; says it has expired when it has not | offer a discount for nonprofits; let us apply a code after we have paid
Performance and reliability > Speed > slow boards | large board; board with many cards; busy board | takes over ten seconds to open; freezes when I scroll; makes the browser tab crash | load cards as I scroll instead of all at once; let us archive old cards in bulk to speed things up
Performance and reliability > Speed > search speed | search; search box; search page | takes forever to show results; misses tasks that clearly match; shows archived tasks first | let us search inside attachments; let us save a search
Performance and reliability > Speed > mobile speed | mobile app; phone app; tablet app | drains the battery fast; takes a minute to start; logs me out when it is in the background | let the mobile app work offline; add a dark mode to the mobile app
Performance and reliability > Sync > offline edits | offline edit; change made offline; edit made on a flight | is lost when the app comes back online; overwrites a colleague's newer change; shows a sync conflict every time | show us both versions when edits clash; let us choose which change wins
Performance and reliability > Sync > real-time updates | live update; real-time view; board refresh | does not show changes until I reload; shows a card in two places at once; lags by several minutes | show who else is viewing a board; highlight cards changed since my last visit
Performance and reliability > Sync > calendar sync | calendar sync; calendar feed; due date calendar | shows tasks on the wrong day; stopped updating last week; creates duplicate events | let the calendar sync both ways; let us pick which boards go to the calendar
Performance and reliability > Outages > downtime | whole app; web app; workspace | was down for most of the morning; showed an error page for an hour; would not load for anyone in our office | send us an email when there is an outage; give us a status page we can follow
Performance and reliability > Outages > error messages | error message; something-went-wrong screen; error popup | appears when I save a task; gives no detail about what failed; shows up in a loop | give error messages a code we can send to support; tell us what to try when something fails
Performance and reliability > Outages > data loss | task description; board; task | disappeared without anyone deleting it; came back empty after an outage; is not in the trash | keep deleted items in the trash for longer; let admins see a log of deletions
Integrations > Chat app link > chat alerts | chat app alert; chat message from the app; chat notification | posts to the wrong channel; stopped after we renamed the channel; posts every small edit | let us pick which events post to chat; let us create a task from a chat message
Integrations > Chat app link > link previews | link preview; pasted task link; link card | shows nothing for private boards; shows the old title; asks for a login every time | show the due date in link previews; let us act on a task from the preview
Integrations > Chat app link > email to task | email-to-task address; forwarded email; board inbox | creates a task with no text; drops the attachments; puts tasks on the wrong board | let us pick the board for each forwarding address; keep the sender as a follower
Integrations > API > rate limits | API; API rate limit; request limit | blocks our script after a few calls; returns errors with no retry time; counts failed calls toward the limit | raise the limit for business plans; add a header that shows the calls left
Integrations > API > webhooks | webhook; event hook; callback | fires twice for each change; stops sending after a timeout; sends the old value, not the new one | let us filter webhooks by board; let us replay failed webhooks
Integrations > API > API docs | API reference; API documentation; code sample page | lists fields that no longer exist; has no example for custom fields; contradicts what the API returns | add examples in more languages; publish a changelog for the API
Integrations > Automations > rules | automation rule; rule; workflow rule | runs twice on the same card; does not run on cards made by an import; cannot be turned off for one board | let rules run on a schedule; let us test a rule before turning it on
Integrations > Automations > rule limits | automation quota; rule run limit; monthly run count | ran out halfway through the month; counts rules that failed; resets on the wrong day | show how many runs are left; let us buy extra runs
Integrations > Automations > forms | intake form; request form; form | does not create a task when submitted; loses the answers to required fields; cannot be opened by people outside | let form answers fill custom fields; let us add a file upload to forms
"""
#: two subcategories that spike in the three weeks after a release
SPIKES = {"timeline zoom": "4.3", "offline edits": "4.7"}
#: each tool's share of the items
SHARES = {
    "helpdesk": 0.45,
    "board": 0.12,
    "chat": 0.08,
    "calls": 0.04,
    "interviews": 0.01,
    "survey": 0.30,
}
START = date(2025, 12, 1)
DAYS = 365
SPIKE_DAYS = 21

PROBLEM = [
    "The {obj} {p}.",
    "Since the last update, the {obj} {p}.",
    "Every time we use the {obj}, it {p}.",
    "Is it normal that the {obj} {p}?",
    "We keep seeing the same thing: the {obj} {p}.",
    "Quick one: the {obj} {p} for a few of us.",
    "Our {obj} {p}, and it is slowing the whole team down.",
    "For some reason the {obj} {p}.",
]
REQUEST = [
    "Could you {r}?",
    "It would really help if you could {r}.",
    "Please {r}.",
    "Our team keeps asking: can you {r}?",
    "Feature idea: {r}.",
    "We would pay more if you would {r}.",
    "Is there any plan to {r}?",
]
CONTEXT = [
    "We have about {n} people on the account.",
    "We use the boards for our weekly planning.",
    "This is for our marketing team.",
    "We moved over from spreadsheets last year.",
    "Most of us work from the web app, a few from phones.",
    "We run all our client projects through it.",
    "Our team is spread across three time zones.",
    "I am the admin for our workspace.",
    "It happens on both of our office laptops.",
    "We have tried it in two different browsers.",
    "We are on the {plan} plan, if that matters.",
    "Our busiest week is coming up, so this is urgent for us.",
]
GREETING = [
    "Hi there,",
    "Hello team,",
    "Hi,",
    "Good morning!",
    "Hey support,",
    "Dear Quillmere team,",
]
SMALL_TALK = [
    "Hope you are all well.",
    "Hope you had a nice weekend.",
    "Sorry for the long message.",
    "Thanks in advance for any help.",
    "Happy Friday!",
    "I know you are busy, so I will keep it short.",
]
CLOSING = [
    "Thanks!",
    "Thanks for your help.",
    "Cheers,",
    "Best regards,",
    "Many thanks,",
    "Kind regards,",
]
LEGAL = [
    (
        "CONFIDENTIALITY NOTICE: This message and any attachments are for the named recipient "
        "only. If you received it in error, please delete it and tell the sender."
    ),
    (
        "This email may contain private information. Do not share it without the sender's "
        "permission. Please think of the planet before printing."
    ),
]
AUTO_REPLY = [
    (
        "I am out of the office until {day} with limited access to email. For urgent matters, "
        "please contact {name} at {email}."
    ),
    (
        "Thank you for your email. This is an automatic reply: I am away and will answer when "
        "I am back."
    ),
]
AGENT = [
    "Thanks for reaching out! I have shared this with our product team.",
    "Could you send a screenshot and tell me which browser you are using?",
    "I am sorry for the trouble. Our engineers are looking into it.",
    "This should be fixed now. Could you check on your side?",
    "I am going to close this ticket for now. Reply any time to open it again.",
    "Thanks for your patience while we look into this.",
    "I have added your vote to the request. We will update you here.",
]
CUSTOMER_REPLY = [
    "Thanks, that worked.",
    "It is still happening for us.",
    "Any update on this?",
    "Here is the screenshot you asked for.",
    "We are using the latest version of the browser.",
    "OK, thanks for letting me know.",
]
BOARD_STAFF = [
    "Thanks for the idea! We have added it to our list.",
    "This is now planned for a later release.",
    "We are merging this with a similar request.",
    "Thanks, everyone, for the votes. Keep the details coming.",
]
BOARD_ME_TOO = ["+1", "Same here.", "We need this too.", "Upvoted. This would save us hours."]
CHAT_RELAY = [
    "Heard from {customer} today: {s}",
    "FYI, from a call with {customer}: {s}",
    "Another one for the list, from {customer}: {s}",
    "{customer} asked me to pass this on: {s}",
]
CHAT_REPLY = [
    "Is there a ticket for this?",
    "Adding it to the tracker.",
    ":+1:",
    "We saw this last week too.",
    "Thanks for flagging.",
    "Looping in the team that owns this.",
]
CHAT_BOT = [
    "Reminder: please add new feedback to the tracker by Friday.",
    "Weekly digest: the feedback tracker has new items to sort.",
]
CALL_HOST = [
    "Let me share my screen.",
    "So here you can see the board view.",
    "This is where most teams start.",
    "I will show you the reports next.",
    "Good question, let me check with the team and get back to you.",
    "Most of our customers set this up in the first week.",
    "Let me pull up the pricing page.",
]
CALL_SMALL = [
    "Thanks for joining today.",
    "Can everyone hear me?",
    "How is the weather over there?",
    "Sorry, I was on mute.",
    "Um, yes, go ahead.",
]
CALL_PROSPECT = [
    "That looks good.",
    "How long does it take to set up?",
    "Do you have a discount for a yearly plan?",
    "We would need to show this to our IT team first.",
    "Right, that makes sense.",
]
QUESTIONS = [
    "Can you walk me through a normal week for your team?",
    "Which parts of the app do you use the most?",
    "What was the last thing that annoyed you?",
    "How do you share plans with people outside the team?",
    "What do you do when a date slips?",
    "If you could change one thing, what would it be?",
    "How did you work before you used the app?",
    "Tell me about the reports you send.",
    "What would make you recommend it to a friend?",
]
ANSWER_FILLER = [
    "That is a good question.",
    "Let me think about that for a second.",
    "Honestly, it depends on the week.",
    "We mostly just get on with it.",
    "I would have to ask my team about that.",
    "It is fine for most of what we do.",
]
SURVEY_VAGUE = [
    "Great tool!",
    "It's fine.",
    "Love it",
    "n/a",
    "ok",
    "Could be better",
    "Good value.",
]
SYLLABLES = [
    "ka",
    "ren",
    "tol",
    "vi",
    "mar",
    "sen",
    "lo",
    "bri",
    "dan",
    "el",
    "fi",
    "gor",
    "ha",
    "is",
    "jun",
    "ko",
    "li",
    "mo",
    "na",
    "or",
    "pe",
    "quin",
    "ra",
    "su",
    "ta",
    "ul",
    "ve",
    "wyn",
    "xa",
    "yo",
    "zel",
]
COMPANY_WORDS = ["Labs", "Studio", "Group", "Works", "Partners", "Collective", "Agency", "Systems"]


def taxonomy() -> list[dict]:
    """Return the hidden taxonomy: one dict per subcategory, with its phrase banks."""
    rows = []
    for line in BANK.strip().splitlines():
        path, objects, problems, requests = (part.strip() for part in line.split("|"))
        theme, category, subcategory = (part.strip() for part in path.split(">"))
        rows.append(
            {
                "theme": theme,
                "category": category,
                "subcategory": subcategory,
                "objects": [part.strip() for part in objects.split(";")],
                "problems": [part.strip() for part in problems.split(";")],
                "requests": [part.strip() for part in requests.split(";")],
            }
        )
    return rows


def _split(n_items: int) -> dict[str, int]:
    """Return how many items each tool gets, at least one each, adding up to ``n_items``."""
    counts = {tool: max(1, round(n_items * share)) for tool, share in SHARES.items()}
    counts["helpdesk"] += n_items - sum(counts.values())
    if counts["helpdesk"] < 1:
        raise ValueError(f"n_items must be at least {len(SHARES) + 1}, not {n_items}.")
    return counts


class _World:
    """The invented company: its people, customers, releases, and the topic each item gets."""

    def __init__(self, n_items: int, seed: int):
        self.rng = random.Random(seed)
        rng = self.rng
        self.subs = taxonomy()
        order = list(range(len(self.subs)))
        rng.shuffle(order)  # a long tail: a few common issues and many rare ones
        self.base = [0.0] * len(self.subs)
        for rank, index in enumerate(order):
            self.base[index] = 1 / (rank + 1) ** 1.1
        for index, sub in enumerate(self.subs):  # rare, except just after their release
            if sub["subcategory"] in SPIKES:
                self.base[index] = 1 / 45**1.1
        self.releases = []
        day = 20
        for minor in range(10):
            self.releases.append((f"4.{minor}", START + timedelta(days=day)))
            day += rng.randint(30, 40)
        self.release_day = {version: (when - START).days for version, when in self.releases}
        self.customers = []
        names: set[str] = set()
        for number in range(max(12, n_items // 25)):
            name = f"{self._word(2)} {rng.choice(COMPANY_WORDS)}"
            while name in names:  # names are unique, so a name finds one account
                name = f"{self._word(2)} {rng.choice(COMPANY_WORDS)}"
            names.add(name)
            domain = name.split()[0].lower() + f"{number}.example"
            segment = rng.choices(["small business", "mid-market", "enterprise"], [6, 3, 1])[0]
            plan_weights = {
                "small business": [5, 4, 1, 0],
                "mid-market": [1, 4, 4, 1],
                "enterprise": [0, 1, 3, 6],
            }[segment]
            plan = rng.choices(["free", "team", "business", "enterprise"], plan_weights)[0]
            people = [self._person(domain) for _ in range(rng.randint(1, 4))]
            self.customers.append(
                {
                    "account_id": f"acct-{number + 1:04d}",
                    "name": name,
                    "domain": domain,
                    "segment": segment,
                    "plan": plan,
                    "people": people,
                }
            )
        self.agents = [self._person("quillmere.example") for _ in range(8)]
        self.staff = [self._person("quillmere.example") for _ in range(12)]

    def _word(self, syllables: int) -> str:
        return "".join(self.rng.choice(SYLLABLES) for _ in range(syllables)).capitalize()

    def _person(self, domain: str) -> dict:
        first, last = self._word(2), self._word(3)
        return {"name": f"{first} {last}", "email": f"{first}.{last}@{domain}".lower()}

    def day(self) -> int:
        """Return a day number, with fewer items on weekends."""
        while True:
            day = self.rng.randrange(DAYS)
            if (START + timedelta(days=day)).weekday() < 5 or self.rng.random() < 0.35:
                return day

    def days(self, n: int) -> list[int]:
        """Return ``n`` day numbers in order, so ids rise with time."""
        return sorted(self.day() for _ in range(n))

    def topic(self, day: int, exclude: int | None = None) -> int:
        """Return a subcategory index for an item made on ``day``."""
        weights = list(self.base)
        for index, sub in enumerate(self.subs):
            version = SPIKES.get(sub["subcategory"])
            if version is not None:
                since = day - self.release_day[version]
                if 0 <= since < SPIKE_DAYS:
                    weights[index] += 0.6 * (1 - since / SPIKE_DAYS)
        if exclude is not None:
            weights[exclude] = 0.0
        return self.rng.choices(range(len(self.subs)), weights)[0]

    def statement(self, sub: int, kind: str | None = None) -> str:
        """Return one sentence that states the issue in subcategory ``sub``."""
        bank = self.subs[sub]
        kind = kind or self.rng.choices(["problem", "request"], [3, 1])[0]
        obj = self.rng.choice(bank["objects"])
        if kind == "problem":
            text = self.rng.choice(PROBLEM).format(obj=obj, p=self.rng.choice(bank["problems"]))
        else:
            text = self.rng.choice(REQUEST).format(r=self.rng.choice(bank["requests"]))
        return text[0].upper() + text[1:]

    def typos(self, text: str, rate: float = 0.06) -> str:
        """Return ``text`` with the middle letters of a few words swapped."""
        words = text.split(" ")
        for i, word in enumerate(words):
            if len(word) > 4 and word.isalpha() and self.rng.random() < rate:
                j = self.rng.randrange(1, len(word) - 2)
                words[i] = word[:j] + word[j + 1] + word[j] + word[j + 2 :]
        return " ".join(words)

    def context(self, customer: dict) -> str:
        line = self.rng.choice(CONTEXT)
        return line.format(n=self.rng.randint(4, 400), plan=customer["plan"])

    def when(self, day: int, hour_from: int = 7, hour_to: int = 19) -> datetime:
        start = datetime.combine(START + timedelta(days=day), datetime.min.time(), UTC)
        return start + timedelta(seconds=self.rng.randrange(hour_from * 3600, hour_to * 3600))

    def path(self, sub: int | None) -> list[str] | None:
        if sub is None:
            return None
        row = self.subs[sub]
        return [row["theme"], row["category"], row["subcategory"]]


class _Noise(set):
    """The kinds of noise planted in one item, and the exact text of each piece."""

    def __init__(self, kinds=()):
        super().__init__(kinds)
        self.texts: list[list[str]] = []

    def plant(self, kind: str, text: str | None = None) -> None:
        self.add(kind)
        if text:
            self.texts.append([kind, text])


def _stamp(moment: datetime) -> str:
    return moment.strftime("%Y-%m-%dT%H:%M:%SZ")


def _issue(w: _World, day: int, two_issue_rate: float) -> tuple[int, int | None]:
    sub = w.topic(day)
    second = w.topic(day, exclude=sub) if w.rng.random() < two_issue_rate else None
    return sub, second


def _signals(
    w: _World, sub: int, second: int | None, kind: str | None, typos: bool, noise: set
) -> list:
    """Return the signal sentences for one item: one or two for its issue, one for a second."""
    found = [w.statement(sub, kind)]
    if w.rng.random() < 0.3:
        found.append(w.statement(sub, kind))
    if second is not None:
        found.append(w.statement(second, kind))
    if not typos:
        return found
    changed = [w.typos(text) for text in found]
    if changed != found:
        noise.add("typos")
    return changed


def _email(w: _World, person: dict, customer: dict, signals: list[str], noise: set) -> str:
    parts = [w.rng.choice(GREETING)]
    noise.plant("greeting", parts[0])
    if w.rng.random() < 0.4:
        parts.append(w.rng.choice(SMALL_TALK))
        noise.plant("small talk", parts[-1])
    body = list(signals)
    if w.rng.random() < 0.7:
        body.insert(w.rng.randint(0, len(body)), w.context(customer))
    parts.append(" ".join(body))
    first = person["name"].split()[0]
    signature = f"{w.rng.choice(CLOSING)}\n{person['name']}\n{customer['name']}"
    if w.rng.random() < 0.5:
        signature += f"\nPhone: 555-01{w.rng.randint(0, 99):02d}"
    if w.rng.random() < 0.3:
        signature = f"{w.rng.choice(CLOSING)}\n{first}\nSent from my phone"
    parts.append(signature)
    noise.plant("signature", signature)
    if w.rng.random() < 0.3:
        parts.append(w.rng.choice(LEGAL))
        noise.plant("legal footer", parts[-1])
    return "\n\n".join(parts)


def _phone(w: _World, agent: dict, customer: dict, signals: list[str], noise: set) -> str:
    lines = [
        f"Agent: Thank you for calling Quillmere support, this is {agent['name'].split()[0]}.",
        "Customer: Hi, um, yes.",
    ]
    for text in signals:
        lines.append(f"Customer: {text}")
        lines.append("Agent: " + w.rng.choice(["I see.", "OK, got it.", "Right.", "Mm-hm."]))
    lines.append(f"Customer: {w.context(customer)}")
    lines.append("Agent: " + w.rng.choice(AGENT))
    lines.append("Customer: Great, thanks. Bye.")
    noise.plant("greeting", lines[0].removeprefix("Agent: "))
    noise.plant("small talk", "Hi, um, yes.")
    noise.plant("small talk", "Great, thanks. Bye.")
    for line in lines[2:]:
        if line.startswith("Agent: "):
            noise.plant("agent macro", line.removeprefix("Agent: "))
    return "\n".join(lines)


def _helpdesk(w: _World, n: int, out: Path, truth: list) -> None:
    days = w.days(n)
    tickets, firsts = [], []
    for number in range(n):
        tid = 10_001 + number
        day = days[number]
        customer = w.rng.choice(w.customers)
        person = w.rng.choice(customer["people"])
        agent = w.rng.choice(w.agents)
        noise = _Noise()
        duplicate_of = None
        if firsts and w.rng.random() < 0.03:  # a near duplicate: same words, new wrapping
            original = w.rng.choice(firsts)
            sub, second, signals = original["sub"], original["second"], original["signals"]
            duplicate_of = f"helpdesk:{original['id']}"
            noise.plant("near duplicate")
        else:
            sub, second = _issue(w, day, 0.08)
            kind = w.rng.choices(["problem", "request"], [85, 15])[0]
            signals = _signals(w, sub, second, kind, w.rng.random() < 0.2, noise)
        opening = list(signals)
        via = w.rng.choices(["email", "chat", "phone"], [55, 30, 15])[0]
        created = w.when(day)
        if duplicate_of:  # a duplicate comes after the item it copies
            created = max(created, original["created"] + timedelta(hours=1))
        if via == "email":
            body = _email(w, person, customer, signals, noise)
        elif via == "chat":
            hello = w.rng.choice(["hi", "hello", "hey there"])
            body = " ".join([hello, *signals])
            noise.plant("greeting", hello)
        else:
            body = _phone(w, agent, customer, signals, noise)
        events = [
            {
                "type": "message",
                "via": via,
                "author_role": "customer",
                "author_email": person["email"],
                "created_at": _stamp(created),
                "body": body,
            }
        ]
        touches = min(30, 1 + int(w.rng.expovariate(1 / 2.5)))
        moment = created
        for touch in range(1, touches):
            moment += timedelta(hours=w.rng.uniform(0.2, 30))
            if moment >= _end():  # the export stops at the end of the year
                break
            if touch % 2 == 1:
                text = w.rng.choice(AGENT)
                noise.plant("agent macro", text)
                events.append(
                    {
                        "type": "message",
                        "via": via,
                        "author_role": "agent",
                        "author_email": agent["email"],
                        "created_at": _stamp(moment),
                        "body": text,
                    }
                )
                continue
            roll = w.rng.random()
            if roll < 0.06:
                away = (moment + timedelta(days=5)).strftime("%B %d")
                other = w.rng.choice(customer["people"])
                text = w.rng.choice(AUTO_REPLY).format(
                    day=away, name=other["name"], email=other["email"]
                )
                noise.plant("auto-reply", text)
            elif roll < 0.25:
                again = w.statement(sub)
                signals = [*signals, again]
                text = f"{w.rng.choice(CUSTOMER_REPLY)} {again}"
            else:
                text = w.rng.choice(CUSTOMER_REPLY)
            if via == "email" and w.rng.random() < 0.5:
                quoted = "\n".join("> " + line for line in events[-1]["body"].splitlines())
                block = f"On {events[-1]['created_at'][:10]}, Quillmere Support wrote:\n{quoted}"
                text += f"\n\n{block}"
                noise.plant("quoted reply", block)
            events.append(
                {
                    "type": "message",
                    "via": via,
                    "author_role": "customer",
                    "author_email": person["email"],
                    "created_at": _stamp(moment),
                    "body": text,
                }
            )
        status = w.rng.choices(["solved", "closed", "pending", "open"], [60, 20, 10, 10])[0]
        solved_at = moment + timedelta(hours=w.rng.uniform(0.1, 4))
        solved = _stamp(solved_at)
        done = status in ("solved", "closed") and solved_at < _end()
        status = status if done or status in ("pending", "open") else "open"
        true_theme = w.subs[sub]["theme"]
        area = true_theme if w.rng.random() < 0.85 else w.rng.choice(w.subs)["theme"]
        obj = w.rng.choice(w.subs[sub]["objects"])
        subject = w.rng.choice(
            [
                f"{obj[0].upper()}{obj[1:]} issue",
                "Question",
                "Help please",
                f"Problem with the {obj}",
                "Urgent",
                f"Re: {obj}",
            ]
        )
        hours = datetime.strptime(solved, "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=UTC) - created
        tickets.append(
            {
                "id": tid,
                "subject": subject,
                "status": status,
                "priority": w.rng.choices(["low", "normal", "high", "urgent"], [20, 55, 20, 5])[0],
                "product_area": area,
                "requester": {"email": person["email"]},
                "created_at": _stamp(created),
                "solved_at": solved if done else None,
                "time_to_resolve_hours": round(hours.total_seconds() / 3600, 1) if done else None,
                "events": events,
            }
        )
        firsts.append(
            {"id": tid, "sub": sub, "second": second, "signals": opening, "created": created}
        )
        truth.append(
            _label(w, f"helpdesk:{tid}", "helpdesk", sub, second, duplicate_of, signals, noise)
        )
    folder = out / "helpdesk"
    folder.mkdir(parents=True)
    page_size = 500
    for page in range(0, max(1, len(tickets)), page_size):
        number = page // page_size + 1
        rest = page + page_size < len(tickets)
        body = {
            "tickets": tickets[page : page + page_size],
            "page": number,
            "next_page": f"tickets_page_{number + 1:03d}.json" if rest else None,
        }
        _write_json(folder / f"tickets_page_{number:03d}.json", body)


def _label(w, item_id, tool, sub, second, duplicate_of, signals, noise) -> dict:
    return {
        "id": item_id,
        "source_tool": tool,
        "path": w.path(sub),
        "second_path": w.path(second),
        "duplicate_of": duplicate_of,
        "signal": list(signals),
        "noise": sorted(noise),
        "noise_text": noise.texts,
    }


def _board(w: _World, n: int, out: Path, truth: list) -> None:
    days = w.days(n)
    posts, earlier = [], []
    for number in range(n):
        pid = 501 + number
        day = days[number]
        customer = w.rng.choice(w.customers)
        person = w.rng.choice(customer["people"])
        noise = _Noise()
        duplicate_of = None
        if earlier and w.rng.random() < 0.04:
            sub, second, duplicate_of, after = w.rng.choice(earlier)
            noise.plant("near duplicate")
        else:
            sub, second = _issue(w, day, 0.05)
        request = w.rng.choice(w.subs[sub]["requests"])
        title = request[0].upper() + request[1:]
        signals = [title, *_signals(w, sub, second, "request", w.rng.random() < 0.15, noise)]
        details = list(signals[1:])
        if w.rng.random() < 0.6:
            details.append(w.context(customer))
        if w.rng.random() < 0.3:
            details.insert(0, w.rng.choice(SMALL_TALK))
            noise.plant("small talk", details[0])
        created = w.when(day)
        if duplicate_of:
            created = max(created, after + timedelta(hours=1))
        moment = created
        comments = []
        for _ in range(min(12, int(w.rng.expovariate(1 / 2)))):
            moment += timedelta(hours=w.rng.uniform(1, 200))
            if moment >= _end():
                break
            commenter = w.rng.choice(w.rng.choice(w.customers)["people"])
            roll = w.rng.random()
            if roll < 0.2:
                staff = w.rng.choice(w.staff)
                reply = w.rng.choice(BOARD_STAFF)
                comments.append(
                    {
                        "author": staff["name"],
                        "is_staff": True,
                        "body": reply,
                        "created_at": _stamp(moment),
                    }
                )
                noise.plant("staff reply", reply)
                continue
            if roll < 0.55:
                text = w.rng.choice(BOARD_ME_TOO)
                noise.plant("me too", text)
            else:
                text = w.statement(sub, "request")
                signals.append(text)
            comments.append(
                {
                    "author": commenter["name"],
                    "author_email": commenter["email"],
                    "is_staff": False,
                    "body": text,
                    "created_at": _stamp(moment),
                }
            )
        posts.append(
            {
                "id": pid,
                "title": title,
                "details": " ".join(details),
                "author": {"name": person["name"], "email": person["email"]},
                "votes": min(800, int(w.rng.paretovariate(1.1))),
                "status": w.rng.choices(
                    ["under review", "planned", "in progress", "done", "declined"],
                    [50, 20, 10, 10, 10],
                )[0],
                "created_at": _stamp(created),
                "comments": comments,
            }
        )
        earlier.append((sub, second, f"board:{pid}", created))
        truth.append(_label(w, f"board:{pid}", "board", sub, second, duplicate_of, signals, noise))
    _write_json(out / "board" / "posts.json", {"posts": posts, "exported_at": _stamp(_end())})


def _end() -> datetime:
    return datetime.combine(START + timedelta(days=DAYS), datetime.min.time(), UTC)


def _chat(w: _World, n: int, out: Path, truth: list) -> None:
    days = w.days(n)
    users = {
        f"U{index:03d}": {"name": person["name"], "is_bot": False}
        for index, person in enumerate(w.staff)
    }
    users["B001"] = {"name": "Tracker Bot", "is_bot": True}
    staff_ids = [key for key, user in users.items() if not user["is_bot"]]
    by_day: dict[str, list] = {}
    for number in range(n):
        day = days[number]
        moment = w.when(day, 8, 18)
        ts = f"{moment.timestamp():.0f}.{number:06d}"
        noise = _Noise()
        messages = []
        if w.rng.random() < 0.1:
            bot = w.rng.choice(CHAT_BOT)
            messages.append({"ts": ts, "user": "B001", "subtype": "bot_message", "text": bot})
            noise.plant("bot message", bot)
            truth.append(_label(w, f"chat:{ts}", "chat", None, None, None, [], noise))
        else:
            sub, second = _issue(w, day, 0.05)
            signals = _signals(w, sub, second, None, w.rng.random() < 0.25, noise)
            customer = w.rng.choice(w.customers)["name"]
            text = w.rng.choice(CHAT_RELAY).format(customer=customer, s=" ".join(signals))
            messages.append({"ts": ts, "user": w.rng.choice(staff_ids), "text": text})
            for reply in range(min(8, int(w.rng.expovariate(1 / 1.5)))):
                moment += timedelta(minutes=w.rng.uniform(1, 90))
                reply_ts = f"{moment.timestamp():.0f}.{number:05d}{reply}"
                if w.rng.random() < 0.2:
                    again = w.statement(sub)
                    signals.append(again)
                    other = w.rng.choice(w.customers)["name"]
                    reply_text = f"Same from {other}: {again}"
                else:
                    reply_text = w.rng.choice(CHAT_REPLY)
                    noise.plant("chatter", reply_text)
                messages.append(
                    {
                        "ts": reply_ts,
                        "user": w.rng.choice(staff_ids),
                        "text": reply_text,
                        "thread_ts": ts,
                    }
                )
            if len(messages) > 1:
                messages[0]["thread_ts"] = ts
                messages[0]["reply_count"] = len(messages) - 1
            truth.append(_label(w, f"chat:{ts}", "chat", sub, second, None, signals, noise))
        by_day.setdefault((START + timedelta(days=day)).isoformat(), []).extend(messages)
    folder = out / "chat" / "customer-feedback"
    folder.mkdir(parents=True)
    _write_json(out / "chat" / "users.json", users)
    for day_name in sorted(by_day):
        messages = sorted(by_day[day_name], key=lambda message: float(message["ts"]))
        _write_json(folder / f"{day_name}.json", messages)


def _vtt_time(seconds: float) -> str:
    whole = int(seconds)
    return (
        f"{whole // 3600:02d}:{whole // 60 % 60:02d}:{whole % 60:02d}.{int(seconds % 1 * 1000):03d}"
    )


def _calls(w: _World, n: int, out: Path, truth: list) -> None:
    days = w.days(n)
    folder = out / "calls"
    folder.mkdir(parents=True)
    for number in range(n):
        call_id = f"call-{number + 1:05d}"
        day = days[number]
        host = w.rng.choice(w.staff)
        customer = w.rng.choice(w.customers)
        prospect = w.rng.choice(customer["people"])
        sub, second = _issue(w, day, 0.3)
        signals = _signals(w, sub, second, None, False, _Noise())
        turns = [(host, t) for t in w.rng.sample(CALL_SMALL, 2)]
        noise = _Noise()
        for _, text in turns:
            noise.plant("small talk", text)
        pending = list(signals)
        for _ in range(w.rng.randint(18, 56)):
            roll = w.rng.random()
            if pending and roll < 0.12:
                turns.append((prospect, pending.pop(0)))
            elif roll < 0.55:
                turns.append((host, w.rng.choice(CALL_HOST)))
                noise.plant("demo talk", turns[-1][1])
            else:
                turns.append((prospect, w.rng.choice(CALL_PROSPECT)))
        turns.extend((prospect, text) for text in pending)
        clock, cues = 2.0, ["WEBVTT", ""]
        for speaker, text in turns:
            length = 2 + len(text) / 14
            cues += [
                f"{_vtt_time(clock)} --> {_vtt_time(clock + length)}",
                f"<v {speaker['name']}>{text}",
                "",
            ]
            clock += length + w.rng.uniform(0.3, 4)
        meta = {
            "id": call_id,
            "title": f"Quillmere demo for {customer['name']}",
            "started_at": _stamp(w.when(day, 8, 17)),
            "duration_seconds": round(clock),
            "participants": [
                {"name": host["name"], "email": host["email"], "role": "host"},
                {"name": prospect["name"], "email": prospect["email"], "role": "guest"},
            ],
            "transcript_file": f"{call_id}.vtt",
        }
        _write_json(folder / f"{call_id}.json", meta)
        (folder / f"{call_id}.vtt").write_text("\n".join(cues), encoding="utf-8", newline="\n")
        truth.append(_label(w, f"calls:{call_id}", "calls", sub, second, None, signals, noise))


def _interviews(w: _World, n: int, out: Path, truth: list) -> None:
    days = w.days(n)
    folder = out / "interviews"
    folder.mkdir(parents=True)
    for number in range(n):
        day = days[number]
        customer = w.rng.choice(w.customers)
        person = w.rng.choice(customer["people"])
        researcher = w.rng.choice(w.staff[:3])
        sub, second = _issue(w, day, 0.5)
        signals: list[str] = []
        noise = _Noise()
        noise.plant("small talk", "Thanks for making the time today. Is it OK if I record this?")
        noise.plant("small talk", "Sure, no problem.")
        role = w.rng.choice(["team lead", "project manager", "operations manager", "designer"])
        lines = [
            f"Interview: how {customer['name']} plans its work",
            f"Date: {(START + timedelta(days=day)).isoformat()}",
            f"Interviewer: {researcher['name']}",
            f"Participant: {person['name']}, {role} at {customer['name']}",
            f"Company: {customer['name']}",
            "",
            "Interviewer: Thanks for making the time today. Is it OK if I record this?",
            "",
            "Participant: Sure, no problem.",
            "",
        ]
        for _ in range(w.rng.randint(30, 75)):
            question = w.rng.choice(QUESTIONS)
            lines += [f"Interviewer: {question}", ""]
            noise.plant("interviewer questions", question)
            answer = [w.rng.choice(ANSWER_FILLER)] if w.rng.random() < 0.5 else []
            if answer:
                noise.plant("filler", answer[0])
            for _ in range(w.rng.randint(1, 4)):
                roll = w.rng.random()
                if roll < 0.15:
                    issue = second if second is not None and w.rng.random() < 0.4 else sub
                    text = w.statement(issue)
                    signals.append(text)
                    answer.append(text)
                else:
                    answer.append(w.context(customer))
            lines += [f"Participant: {' '.join(answer)}", ""]
        if not signals:
            text = w.statement(sub)
            signals.append(text)
            lines += [f"Interviewer: {QUESTIONS[5]}", "", f"Participant: {text}", ""]
            noise.plant("interviewer questions", QUESTIONS[5])
        name = f"{(START + timedelta(days=day)).isoformat()}-interview-{number + 1:03d}.txt"
        (folder / name).write_text("\n".join(lines), encoding="utf-8", newline="\n")
        truth.append(
            _label(w, f"interviews:{name[:-4]}", "interviews", sub, second, None, signals, noise)
        )


def _survey(w: _World, n: int, out: Path, truth: list) -> None:
    days = w.days(n)
    folder = out / "survey"
    folder.mkdir(parents=True)
    rows = []
    for number in range(n):
        response_id = f"R{number + 1:06d}"
        day = days[number]
        customer = w.rng.choice(w.customers)
        person = w.rng.choice(customer["people"])
        roll = w.rng.random()
        sub = second = None
        signals: list[str] = []
        noise = _Noise()
        if roll < 0.4:
            comment, score = "", w.rng.randint(5, 10)
            noise.plant("blank")
        elif roll < 0.6:
            comment, score = w.rng.choice(SURVEY_VAGUE), w.rng.randint(6, 10)
            noise.plant("vague", comment)
        else:
            sub, second = _issue(w, day, 0.05)
            signals = _signals(w, sub, second, None, w.rng.random() < 0.3, noise)
            comment, score = " ".join(signals), w.rng.randint(0, 8)
        rows.append([response_id, _stamp(w.when(day, 0, 24)), person["email"], score, comment])
        truth.append(
            _label(w, f"survey:{response_id}", "survey", sub, second, None, signals, noise)
        )
    with open(folder / "responses.csv", "w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["response_id", "submitted_at", "email", "score", "comment"])
        writer.writerows(rows)


def _write_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=1, ensure_ascii=False), encoding="utf-8", newline="\n")


def generate(out_dir: str | Path, n_items: int = 10_000, seed: int = 42) -> dict:
    """Write an invented world of ``n_items`` items to ``out_dir``; return what was made.

    The same ``seed`` and ``n_items`` always give the same files. ``out_dir`` must not
    hold an earlier world: pass a new or empty folder.
    """
    out_dir = Path(out_dir)
    exports, truth_dir = out_dir / "exports", out_dir / "truth"
    if exports.exists() or truth_dir.exists():
        raise FileExistsError(f"{out_dir} already holds a world. Pass a new or empty folder.")
    counts = _split(n_items)
    world = _World(n_items, seed)
    truth: list[dict] = []
    makers = {
        "helpdesk": _helpdesk,
        "board": _board,
        "chat": _chat,
        "calls": _calls,
        "interviews": _interviews,
        "survey": _survey,
    }
    for tool, make in makers.items():
        make(world, counts[tool], exports, truth)
    with open(exports / "accounts.csv", "w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["account_id", "name", "domain", "segment", "plan"])
        for customer in world.customers:
            writer.writerow(
                [customer[key] for key in ("account_id", "name", "domain", "segment", "plan")]
            )
    with open(exports / "releases.csv", "w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["version", "released_on"])
        writer.writerows([version, when.isoformat()] for version, when in world.releases)
    truth_dir.mkdir(parents=True)
    with open(truth_dir / "taxonomy.csv", "w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["theme", "category", "subcategory", "spikes_after_release"])
        for sub in world.subs:
            writer.writerow(
                [
                    sub["theme"],
                    sub["category"],
                    sub["subcategory"],
                    SPIKES.get(sub["subcategory"], ""),
                ]
            )
    with open(truth_dir / "labels.jsonl", "w", encoding="utf-8", newline="\n") as handle:
        handle.writelines(json.dumps(label, ensure_ascii=False) + "\n" for label in truth)
    return {
        "items": n_items,
        "seed": seed,
        "by_tool": counts,
        "exports": exports,
        "truth": truth_dir,
    }
