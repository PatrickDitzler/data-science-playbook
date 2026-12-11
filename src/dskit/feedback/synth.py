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
requests, and a sentence is put together from one of many templates, direct or indirect
(a workaround, sarcasm, a comparison, a question that implies a gap, a competitor, a
request inside praise). Subcategories of one category often share a noun, so they differ
only in a detail. Some items are vague on purpose: their ``depth`` in the truth is 1 or
2 when the text supports only the theme or the category. Noise can look like signal
(problem words in small talk, macros, footers, logs, and asides), and signal can hide
where cleaning looks for noise (in a quoted reply, or restated by an agent, host, or
interviewer). Invented text is still more regular than what real people write.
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
#: more ways to state a problem; {obj} is the thing, {p} what goes wrong with it
PROBLEM += [
    "Not sure if it is just us, but the {obj} {p}.",
    "Heads up that the {obj} {p}.",
    "Ran into this today: the {obj} {p}.",
    "Can someone look at why the {obj} {p}?",
    "Twice this week the {obj} {p}.",
    "Apparently the {obj} {p}, according to three people on my team.",
    "It seems like the {obj} {p} now.",
    "I think the {obj} {p}, but I could be wrong.",
    "So the {obj} {p}, which is a real problem for us.",
    "Weird one: the {obj} {p}.",
    "No idea why, but the {obj} {p}.",
    "Our {obj} {p} again.",
]
REQUEST += [
    "Would love it if you could {r}.",
    "Any chance you could {r}?",
    "We really need you to {r}.",
    "One small wish: {r}.",
    "Would it be possible to {r}?",
    "It would save us a lot of time if you could {r}.",
]
#: indirect ways to raise an issue, each one sentence
WORKAROUND = [
    "For now we just {w} whenever the {obj} {p}.",
    "We have gotten used to it: when the {obj} {p}, we {w}.",
    "No big deal, but we {w} because the {obj} {p}.",
    "Our trick is to {w}, since otherwise the {obj} {p}.",
]
WORKAROUNDS = [
    "reload the page and try again",
    "keep a copy in a spreadsheet",
    "ask our admin to fix it by hand",
    "log out and back in",
    "do it from the phone instead",
    "wait a day and check again",
    "write it down on paper first",
]
SARCASM = [
    "Love how the {obj} {p}, really makes my day.",
    "Great, the {obj} {p} again, just what we needed.",
    "Fun fact: the {obj} {p}, who knew.",
    "Ten out of ten, the {obj} {p} every single time.",
]
COMPARISON = [
    "Last month it was fine, but now the {obj} {p}.",
    "This never happened in our old tool, but here the {obj} {p}.",
]
GAP_QUESTION = [
    "Is there a way to {r}? I looked and could not find one.",
    "Did I miss a setting to {r}?",
    "Do you already {r}, or is that not possible yet?",
]
COMPETITOR = [
    "{rival} has this already, so please {r}.",
    "Before we look at {rival}, could you {r}?",
    "A colleague showed me {rival}, and it would be great if you could {r} like they do.",
]
RIVALS = ["Taskpine", "Planfold", "Boardwise"]
PRAISE = [
    "We love the app overall, and our only wish is that you could {r}.",
    "Great update last week, and it would be perfect if you could also {r}.",
    "Honestly the best planning tool we have used, though it would be even better if you could {r}.",
]
#: the kinds of sentence a problem or a request can come as, with their weights
PROBLEM_KINDS = {"problem": 60, "workaround": 11, "sarcasm": 8, "comparison": 12, "reopened": 9}
REQUEST_KINDS = {"request": 60, "gap question": 15, "competitor": 11, "praise": 14}
#: per category: a noun its subcategories share, and how a vague item names the category
CATEGORY_WORDS = {
    "Boards": ("card", "our boards"),
    "Timelines": ("timeline", "the timeline"),
    "Recurring tasks": ("task", "recurring tasks"),
    "Comments": ("comment", "comments"),
    "Notifications": ("notification", "notifications"),
    "Sharing": ("shared board", "sharing"),
    "Exports": ("export", "exports"),
    "Dashboards": ("dashboard", "the dashboards"),
    "Imports": ("import", "imports"),
    "Sign-in": ("login", "signing in"),
    "Invoices": ("invoice", "our invoices"),
    "Plans and seats": ("plan", "our plan and seats"),
    "Speed": ("app", "how fast things load"),
    "Sync": ("sync", "syncing"),
    "Outages": ("app", "the app going down"),
    "Chat app link": ("chat link", "the chat app link"),
    "API": ("API", "the API"),
    "Automations": ("automation", "automations"),
}
THEME_WORDS = {
    "Planning": "planning our work in the app",
    "Collaboration": "working together in the app",
    "Data and reports": "getting our numbers out of the app",
    "Account and billing": "our account and billing",
    "Performance and reliability": "how fast and reliable the app is",
    "Integrations": "connecting the app to our other tools",
}
VAGUE = [
    "Something is off with {x} lately.",
    "We have had a lot of trouble with {x} this month.",
    "Can someone help with {x}? It is not doing what we expect.",
    "Not happy with {x} right now.",
    "Honestly, we keep running into trouble with {x}.",
]
SHORTHAND = {
    "because": "bc",
    "people": "ppl",
    "please": "pls",
    "with": "w/",
    "without": "w/o",
    "message": "msg",
    "notification": "notif",
    "dashboard": "dash",
    "calendar": "cal",
    "attachment": "attachmt",
    "something": "smth",
    "really": "rly",
    "probably": "prob",
    "you": "u",
}
FILLERS = ["um,", "uh,", "you know,", "like,", "I mean,", "sort of"]
#: customer asides that carry problem words but no issue with the app
TANGENT = [
    "Unrelated, but our office wifi has been awful all week.",
    "Also, the parking here is a nightmare, but that is not your problem.",
    "Side note: my computer is so slow today, nothing to do with you.",
    "Our printer is broken again, so this week is chaos.",
    "By the way, the new logo looks nice.",
    "Sorry, the coffee machine just died and I am not at my best.",
]
SMALL_TALK += [
    "Sorry if this is a silly question.",
    "Our coffee machine is broken, so forgive the typos.",
    "What a week, everything is slow today, including me.",
    "Apologies for the late reply, things have been a mess here.",
]
AGENT += [
    "Sorry for the issue, and thanks for reporting it.",
    "I understand the error is frustrating.",
    "We know this bug is annoying and we are on it.",
    "Sorry that the problem came back.",
]
CLOSING += ["Thanks so much,", "Talk soon,", "All the best,", "Thx,", "Rgds,", "Ta,"]
LEGAL += [
    "The information in this email is for the addressee only. If you got it by error, delete it.",
    "please consider the environment before printing this email",
    "This message was scanned for viruses and errors before it was sent.",
    "Any views here are my own and not those of my company.",
]
ROLES = ["Ops lead", "Project manager", "Office manager", "Head of delivery", "IT admin"]
FOREIGN = {
    "greeting": ["Hola equipo,", "Hallo zusammen,", "Bonjour,", "Olá,"],
    "aside": [
        "Perdón por mi inglés.",
        "Entschuldigung für mein Englisch.",
        "Désolé pour mon anglais.",
        "Desculpe pelo meu inglês.",
    ],
    "closing": ["Gracias,", "Danke und Grüße,", "Merci,", "Obrigado,"],
}
#: survey comments in another language: the text, the theme, and the category if it names one
FOREIGN_SURVEY = [
    ("La app va muy lenta últimamente.", "Performance and reliability", "Speed"),
    ("Die Synchronisierung klappt oft nicht.", "Performance and reliability", "Sync"),
    ("Les factures sont souvent fausses.", "Account and billing", "Invoices"),
    ("As notificações chegam atrasadas.", "Collaboration", "Notifications"),
    ("No me gusta cómo funciona la planificación.", "Planning", None),
]
LOG_LINES = [
    "{t} ERROR [sync-worker] request {h} timed out after 30000 ms",
    "{t} WARN  [ui] retrying save (attempt {n})",
    "{t} INFO  [auth] session refreshed for user {h}",
    "{t} ERROR [api] 502 from upstream, giving up",
    "{t} DEBUG [board] rendered {n} cards in {n}ms",
    "{t} WARN  [cache] stale entry {h}, refetching",
]
LATE_OPENING = [
    "We have a problem with the app, can someone call me?",
    "Something is wrong on our side, please get back to me.",
    "Need help asap, not sure where to start.",
    "Hi, quick question about our workspace.",
]
TOPIC_CHANGE = [
    "Also, different thing:",
    "Unrelated to the above, but",
    "One more while I have you:",
]
CROSSTALK = ["[crosstalk]", "Sorry, go ahead.", "No, you go.", "Sorry, you cut out there."]
#: a feature named with no issue: praise, plain use, or a how-to question
NEUTRAL = [
    "We use the {obj} every day.",
    "The {obj} works great for us.",
    "Quick question: where do I find the {obj} settings?",
    "Our new hires picked up the {obj} quickly.",
    "Thanks for the fix to the {obj} last month.",
    "We mostly use the {obj} for client work.",
    "How do I show the {obj} to a new teammate?",
    "The {obj} has been really handy lately.",
]
#: a problem named but not live: fixed, heard about, or from another tool
SETTLED = [
    "Last year the {obj} {p}, but it has been fine since the fix.",
    "A friend at another company said their {obj} {p}; we have not seen that.",
    "In our old tool the {obj} {p}, so we are glad that is not the case here.",
    "We were worried the {obj} {p}, but it turned out to be our network.",
]
#: how a settled problem ends, after a problem sentence in any of the usual frames
SETTLED_ENDS = [
    "but that was fixed in the last update",
    "but it has been fine since",
    "but that turned out to be our network",
    "at least that is what a friend at another company told me",
    "but that was in our old tool, not here",
    "but only once, and not since",
]
#: a live problem that was fixed and is back, sharing words with a settled one
REOPENED = [
    "That was fixed in the last update, but now the {obj} {p} again.",
    "It was fine for a while, but the {obj} {p} once more.",
]
SURVEY_PRAISE = ["Love the {obj}!", "The {obj} is great.", "{obj} works well.", "Good {obj}."]
OUT_OF_THREAD = [
    "^ same here, adding to the tracker",
    "re the thing above, is there a ticket?",
    "sorry, meant to reply in the thread",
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
        self.last_said: dict[int, tuple[str, str]] = {}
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
        """Return one sentence that states the issue in subcategory ``sub``.

        ``kind`` is "problem" or "request"; each comes in a direct or an indirect form.
        """
        rng, bank = self.rng, self.subs[sub]
        kind = kind or rng.choices(["problem", "request"], [3, 1])[0]
        kinds = PROBLEM_KINDS if kind == "problem" else REQUEST_KINDS
        form = rng.choices(list(kinds), list(kinds.values()))[0]
        templates = {"problem": PROBLEM, "workaround": WORKAROUND, "sarcasm": SARCASM,
                     "comparison": COMPARISON, "reopened": REOPENED, "request": REQUEST, "gap question": GAP_QUESTION,
                     "competitor": COMPETITOR, "praise": PRAISE}[form]  # fmt: skip
        shared = CATEGORY_WORDS[bank["category"]][0]
        obj = shared if rng.random() < 0.45 else rng.choice(bank["objects"])
        problem = rng.choice(bank["problems"])
        if kind == "problem":
            self.last_said[sub] = (obj, problem)  # what a restatement should echo
        text = rng.choice(templates).format(
            obj=obj, p=problem, r=rng.choice(bank["requests"]),
            w=rng.choice(WORKAROUNDS), rival=rng.choice(RIVALS),
        )  # fmt: skip
        if rng.random() < 0.12:
            text = self.shorthand(text)
        return text[0].upper() + text[1:]

    def vague(self, sub: int, depth: int) -> str:
        """Return a sentence that names only the theme (depth 1) or category (depth 2)."""
        row = self.subs[sub]
        about = THEME_WORDS[row["theme"]] if depth == 1 else CATEGORY_WORDS[row["category"]][1]
        text = self.rng.choice(VAGUE).format(x=about)
        return text[0].upper() + text[1:]

    def shorthand(self, text: str) -> str:
        """Return ``text`` with some words in chat shorthand, such as "pls" and "w/"."""
        words = text.split(" ")
        for i, word in enumerate(words):
            short = SHORTHAND.get(word.lower())
            if short and self.rng.random() < 0.7:
                words[i] = short
        return " ".join(words)

    def fillers(self, text: str) -> str:
        """Return ``text`` with a spoken filler or two, such as "um," or "you know,"."""
        words = text.split(" ")
        for _ in range(self.rng.randint(1, 2)):
            words.insert(self.rng.randint(1, max(1, len(words) - 1)), self.rng.choice(FILLERS))
        return " ".join(words)

    def neutral(self, near: int | None = None, templates: list[str] = NEUTRAL) -> str:
        """Return a sentence that names a feature but raises no live issue.

        Most of the time the feature comes from the same category as ``near``, so it
        shares words with the item's real issue.
        """
        rng = self.rng
        pool = range(len(self.subs))
        if near is not None and rng.random() < 0.6:
            category = self.subs[near]["category"]
            pool = [i for i, row in enumerate(self.subs) if row["category"] == category]
        row = self.subs[rng.choice(list(pool))]
        obj = rng.choice([*row["objects"], CATEGORY_WORDS[row["category"]][0]])
        problem = rng.choice(row["problems"])
        if templates is NEUTRAL and rng.random() < 0.35:
            if rng.random() < 0.5:
                templates = SETTLED
            else:  # a problem frame, then an ending that says it is not live
                frame = rng.choice(PROBLEM).format(obj=obj, p=problem).rstrip(".?")
                text = f"{frame}, {rng.choice(SETTLED_ENDS)}."
                return text[0].upper() + text[1:]
        text = rng.choice(templates).format(obj=obj, p=problem)
        return text[0].upper() + text[1:]

    def restate(self, sub: int) -> str:
        """Return a staff member's restatement of the problem, such as "So the X is Y?".

        It echoes the last problem stated for ``sub`` when there is one.
        """
        bank = self.subs[sub]
        obj, problem = self.last_said.get(
            sub, (self.rng.choice(bank["objects"]), self.rng.choice(bank["problems"]))
        )
        head = self.rng.choice(["Just to confirm, the", "So what I am hearing is that the",
                                "Let me make sure I have it: the", "So the"])  # fmt: skip
        return f"{head} {obj} {problem}?"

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
        self.depth = 3  # how deep in the taxonomy the item's text supports its path
        self.near: int | None = None  # the item's issue, so asides can name nearby features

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
    """Return the signal sentences for one item: one or two for its issue, one for a second.

    About one item in eight is vague on purpose: its one sentence names only the category
    or the theme, and ``noise.depth`` records that.
    """
    noise.near = sub
    if w.rng.random() < 0.12:
        noise.depth = w.rng.choices([2, 1], [7, 3])[0]
        found = [w.vague(sub, noise.depth)]
    else:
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


def _signature(w: _World, person: dict, customer: dict) -> str:
    """Return a sign-off in one of several hand-typed forms."""
    first, rng = person["name"].split()[0], w.rng
    phone = f"555-01{rng.randint(0, 99):02d}"
    web = "www." + customer["domain"]
    forms = [
        f"{rng.choice(CLOSING)}\n{person['name']}\n{customer['name']}",
        f"{rng.choice(CLOSING)}\n{person['name']}\n{customer['name']}\nPhone: {phone}",
        f"{rng.choice(CLOSING)}\n{first}\nSent from my phone",
        f"--\n{person['name']}\n{rng.choice(ROLES)} | {customer['name']}\nm: {phone}",
        f"{person['name']} | {rng.choice(ROLES)} | {customer['name']}\n{web}",
        f"thx\n-{first[0]}",
        f"cheers - {first}",
        f"{rng.choice(CLOSING)}\n{first}\nSent from my tablet, please excuse typos",
    ]
    return rng.choices(forms, [20, 20, 15, 12, 10, 8, 7, 8])[0]


def _email(w: _World, person: dict, customer: dict, signals: list[str], noise: set) -> str:
    rng = w.rng
    foreign = rng.random() < 0.03  # a few people write the wrapping in their own language
    parts = [rng.choice(FOREIGN["greeting"] if foreign else GREETING)]
    noise.plant("greeting", parts[0])
    if foreign:
        parts.append(rng.choice(FOREIGN["aside"]))
        noise.plant("other language", parts[-1])
    if rng.random() < 0.4:
        parts.append(rng.choice(SMALL_TALK))
        noise.plant("small talk", parts[-1])
    body = list(signals)
    if rng.random() < 0.7:
        body.insert(rng.randint(0, len(body)), w.context(customer))
    if rng.random() < 0.35:
        mention = w.neutral(noise.near)
        body.insert(rng.randint(0, len(body)), mention)
        noise.plant("neutral mention", mention)
    if rng.random() < 0.25:
        aside = rng.choice(TANGENT)
        body.insert(rng.randint(0, len(body)), aside)
        noise.plant("tangent", aside)
    if body:
        parts.append(" ".join(body))
    if rng.random() < 0.05:
        parts.append(_log(w))
        noise.plant("pasted log", parts[-1])
    if foreign:
        signature = f"{rng.choice(FOREIGN['closing'])}\n{person['name'].split()[0]}"
    else:
        signature = _signature(w, person, customer)
    parts.append(signature)
    noise.plant("signature", signature)
    if rng.random() < 0.3:
        parts.append(rng.choice(LEGAL))
        noise.plant("legal footer", parts[-1])
    return "\n\n".join(parts)


def _log(w: _World) -> str:
    """Return a block of pasted console log lines."""
    rng = w.rng
    lines = [
        rng.choice(LOG_LINES).format(
            t=f"2026-0{rng.randint(1, 9)}-1{rng.randint(0, 9)} 1{rng.randint(0, 9)}:"
            f"{rng.randint(10, 59)}:{rng.randint(10, 59)}",
            h=f"{rng.randrange(16**6):06x}",
            n=rng.randint(2, 900),
        )
        for _ in range(rng.randint(6, 16))
    ]
    return "Here is what the console shows:\n" + "\n".join(lines)


def _phone(
    w: _World, agent: dict, customer: dict, signals: list[str], noise: set, sub: int | None = None
) -> str:
    """Return a phone transcript. ``signals`` may gain the agent's restatement."""
    lines = [
        f"Agent: Thank you for calling Quillmere support, this is {agent['name'].split()[0]}.",
        "Customer: Hi, um, yes.",
    ]
    for index, text in enumerate(list(signals)):
        if w.rng.random() < 0.4:
            spoken = w.fillers(text)
            signals[signals.index(text)] = spoken
            text = spoken
        lines.append(f"Customer: {text}")
        if index == 0 and sub is not None and noise.depth == 3 and w.rng.random() < 0.5:
            said = w.restate(sub)  # the agent restates the issue, which is signal too
            signals.append(said)
            lines.append(f"Agent: {said}")
            lines.append("Customer: Yes, exactly.")
            continue
        lines.append("Agent: " + w.rng.choice(["I see.", "OK, got it.", "Right.", "Mm-hm."]))
    lines.append(f"Customer: {w.context(customer)}")
    lines.append("Agent: " + w.rng.choice(AGENT))
    lines.append("Customer: Great, thanks. Bye.")
    noise.plant("greeting", lines[0].removeprefix("Agent: "))
    noise.plant("small talk", "Hi, um, yes.")
    noise.plant("small talk", "Great, thanks. Bye.")
    for line in lines[2:]:
        if line.startswith("Agent: ") and line.removeprefix("Agent: ") not in signals:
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
            sub, second = original["sub"], original["second"]
            signals = list(original["signals"])
            noise.depth = original["depth"]
            duplicate_of = f"helpdesk:{original['id']}"
            noise.plant("near duplicate")
        else:
            sub, second = _issue(w, day, 0.08)
            kind = w.rng.choices(["problem", "request"], [85, 15])[0]
            signals = _signals(w, sub, second, kind, w.rng.random() < 0.3, noise)
        opening, opening_second = list(signals), second
        via = w.rng.choices(["email", "chat", "phone"], [55, 30, 15])[0]
        # messier threads: the issue only in a forwarded quote, or only at a later touch,
        # or a second issue raised midway
        roomy = day < DAYS - 40 and not duplicate_of
        shape = w.rng.choices(["plain", "forwarded", "late", "turn"], [86, 4, 5, 5])[0]
        if (
            not roomy
            or (shape == "forwarded" and via != "email")
            or (shape == "late" and via == "phone")
        ):
            shape = "plain"
        if shape == "turn" and second is not None:
            shape = "plain"
        created = w.when(day)
        if duplicate_of:  # a duplicate comes after the item it copies
            created = max(created, original["created"] + timedelta(hours=1))
        pending: list[str] = []
        if shape == "forwarded":
            colleague = w.rng.choice(customer["people"])
            sent = (created - timedelta(days=w.rng.randint(1, 6))).date().isoformat()
            note = f"Forwarding this from {colleague['name'].split()[0]}, see below."
            quoted = "> " + " ".join(signals)
            signature = _signature(w, person, customer)
            body = (f"{w.rng.choice(GREETING)}\n\n{note}\n\nOn {sent}, {colleague['name']} wrote:"
                    f"\n{quoted}\n\n{signature}")  # fmt: skip
            noise.plant("forward note", note)
            noise.plant("signature", signature)
        elif shape == "late":
            pending, signals = list(signals), []
            body = w.rng.choice(LATE_OPENING)
            noise.plant("vague opening", body)
        elif via == "email":
            body = _email(w, person, customer, signals, noise)
        elif via == "chat":
            hello = w.rng.choice(["hi", "hello", "hey there"])
            body = " ".join([hello, *signals])
            noise.plant("greeting", hello)
        else:
            body = _phone(w, agent, customer, signals, noise, sub)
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
        if shape == "late":
            touches = max(touches, 7)
        if shape == "turn":
            touches = max(touches, 3)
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
            if pending and touch >= 4:  # the real issue, at last
                text = f"Sorry for the delay. {' '.join(pending)}"
                signals, pending = [*signals, *pending], []
            elif shape == "turn" and second is None:
                second = w.topic(day, exclude=sub)
                change = w.statement(second)
                signals = [*signals, change]
                text = f"{w.rng.choice(TOPIC_CHANGE)} {change}"
            elif roll < 0.06:
                away = (moment + timedelta(days=5)).strftime("%B %d")
                other = w.rng.choice(customer["people"])
                text = w.rng.choice(AUTO_REPLY).format(
                    day=away, name=other["name"], email=other["email"]
                )
                noise.plant("auto-reply", text)
            elif roll < 0.25 and noise.depth == 3:  # a vague item stays vague
                again = w.statement(sub)
                signals = [*signals, again]
                text = f"{w.rng.choice(CUSTOMER_REPLY)} {again}"
            else:
                text = w.rng.choice(CUSTOMER_REPLY)
                if w.rng.random() < 0.3:
                    mention = w.neutral(sub)
                    text = f"{text} {mention}"
                    noise.plant("neutral mention", mention)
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
            {
                "id": tid,
                "sub": sub,
                "second": opening_second,
                "signals": opening,
                "created": created,
                "depth": noise.depth,
            }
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
        "signal": list(dict.fromkeys(signals)),  # a sentence said twice is listed once
        "depth": noise.depth if sub is not None else None,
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
        said = _signals(w, sub, second, "request", w.rng.random() < 0.15, noise)
        if noise.depth == 3:
            request = w.rng.choice(w.subs[sub]["requests"])
            signals = [request[0].upper() + request[1:], *said]
        else:  # a vague post: its title is the vague sentence
            signals = said
        title = signals[0]
        details = list(signals[1:])
        if w.rng.random() < 0.6:
            details.append(w.context(customer))
        if w.rng.random() < 0.3:
            details.append(w.neutral(sub))
            noise.plant("neutral mention", details[-1])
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
                if noise.depth == 3 and w.rng.random() < 0.25:  # a restatement is signal too
                    want = w.rng.choice(w.subs[sub]["requests"])
                    reply = f"Thanks! Just so we track it right, you would like us to {want}."
                    signals.append(reply)
                comments.append(
                    {
                        "author": staff["name"],
                        "is_staff": True,
                        "body": reply,
                        "created_at": _stamp(moment),
                    }
                )
                if reply not in signals:
                    noise.plant("staff reply", reply)
                continue
            if roll < 0.55 or (roll >= 0.63 and noise.depth < 3):  # a vague post stays vague
                text = w.rng.choice(BOARD_ME_TOO)
                noise.plant("me too", text)
            elif roll < 0.63:
                text = w.rng.choice(TANGENT) if w.rng.random() < 0.4 else w.neutral(sub)
                noise.plant("tangent" if text in TANGENT else "neutral mention", text)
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
            if w.rng.random() < 0.3:
                mention = w.neutral(sub)
                text = f"{text} They also said: {mention[0].lower()}{mention[1:]}"
                noise.plant("neutral mention", mention[0].lower() + mention[1:])
            messages.append({"ts": ts, "user": w.rng.choice(staff_ids), "text": text})
            strays = []
            for reply in range(min(8, int(w.rng.expovariate(1 / 1.5)))):
                moment += timedelta(minutes=w.rng.uniform(1, 90))
                reply_ts = f"{moment.timestamp():.0f}.{number:05d}{reply}"
                stray = w.rng.random() < 0.12  # posted to the channel, not the thread
                said = _Noise() if stray else noise
                again = None
                if (stray or noise.depth == 3) and w.rng.random() < 0.2:
                    again = w.statement(sub)
                    other = w.rng.choice(w.customers)["name"]
                    reply_text = f"Same from {other}: {again}"
                elif stray:
                    reply_text = w.rng.choice(OUT_OF_THREAD)
                    said.plant("out of thread", reply_text)
                else:
                    reply_text = w.rng.choice(CHAT_REPLY)
                    said.plant("chatter", reply_text)
                message = {"ts": reply_ts, "user": w.rng.choice(staff_ids), "text": reply_text}
                if stray:
                    strays.append(_label(w, f"chat:{reply_ts}", "chat", sub if again else None,
                                         None, None, [again] if again else [], said))  # fmt: skip
                else:
                    message["thread_ts"] = ts
                    if again:
                        signals.append(again)
                messages.append(message)
            replies = sum("thread_ts" in message for message in messages)
            if replies:
                messages[0]["thread_ts"] = ts
                messages[0]["reply_count"] = replies
            truth.append(_label(w, f"chat:{ts}", "chat", sub, second, None, signals, noise))
            truth.extend(strays)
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
        noise = _Noise()
        signals = _signals(w, sub, second, None, False, noise)
        if w.rng.random() < 0.12:  # the prospect never says it; the host sums it up
            signals, second, noise.depth = [], None, 3
        spoken = [w.fillers(text) if w.rng.random() < 0.5 else text for text in signals]
        signals = list(spoken)
        turns = [(host, t) for t in w.rng.sample(CALL_SMALL, 2)]
        for _, text in turns:
            noise.plant("small talk", text)
        pending = list(spoken)
        restated = not signals
        for _ in range(w.rng.randint(18, 56)):
            roll = w.rng.random()
            if pending and roll < 0.12:
                turns.append((prospect, pending.pop(0)))
                if not restated and noise.depth == 3 and w.rng.random() < 0.35:
                    said = w.restate(sub)
                    signals.append(said)
                    turns += [(host, said), (prospect, "Yes, exactly.")]
                    restated = True
            elif roll < 0.5:
                turns.append((host, w.rng.choice(CALL_HOST)))
                noise.plant("demo talk", turns[-1][1])
            elif roll < 0.56:
                turns.append((w.rng.choice([host, prospect]), w.rng.choice(CROSSTALK)))
                noise.plant("crosstalk", turns[-1][1])
            elif roll < 0.6:
                turns.append((prospect, w.rng.choice(TANGENT)))
                noise.plant("tangent", turns[-1][1])
            else:
                if w.rng.random() < 0.3:
                    turns.append((prospect, w.neutral(sub)))
                    noise.plant("neutral mention", turns[-1][1])
                else:
                    turns.append((prospect, w.rng.choice(CALL_PROSPECT)))
        turns.extend((prospect, text) for text in pending)
        if not signals:
            said = w.restate(sub)
            signals.append(said)
            turns.insert(w.rng.randint(3, len(turns)), (host, said))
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
                    if w.rng.random() < 0.4:
                        text = w.fillers(text)
                    signals.append(text)
                    answer.append(text)
                elif roll < 0.22:
                    answer.append(w.rng.choice(TANGENT))
                    noise.plant("tangent", answer[-1])
                else:
                    if w.rng.random() < 0.4:
                        answer.append(w.neutral(sub))
                        noise.plant("neutral mention", answer[-1])
                    else:
                        answer.append(w.context(customer))
            lines += [f"Participant: {' '.join(answer)}", ""]
            if signals and noise.depth == 3 and w.rng.random() < 0.06:  # a check-back
                said = w.restate(sub)
                signals.append(said)
                lines += [f"Interviewer: {said}", "", "Participant: Yes, that is it.", ""]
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
            if w.rng.random() < 0.5:
                comment = w.neutral(None, SURVEY_PRAISE)
            noise.plant("vague", comment)
        elif roll < 0.62:  # another language: true at theme or category level only
            comment, theme, category = w.rng.choice(FOREIGN_SURVEY)
            choices = [i for i, row in enumerate(w.subs) if row["theme"] == theme
                       and (category is None or row["category"] == category)]  # fmt: skip
            sub, score = w.rng.choice(choices), w.rng.randint(0, 6)
            signals = [comment]
            noise.depth = 2 if category else 1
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
    """Write an invented world of about ``n_items`` items to ``out_dir``; return what was made.

    A chat reply posted outside its thread becomes an item of its own, so the count
    returned in ``items`` can be a little above ``n_items``.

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
    made: dict[str, int] = {}
    for label in truth:
        made[label["source_tool"]] = made.get(label["source_tool"], 0) + 1
    return {
        "items": len(truth),
        "seed": seed,
        "by_tool": made,
        "exports": exports,
        "truth": truth_dir,
    }
