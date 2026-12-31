"""The Help of the new window, in short topics for everyday users.

Each topic has: 'In short' (one or two plain sentences), the steps, good-to-know points, a button to the page it is
about, and the full text of the guide (gui_help, the same text as the classic window and 'HOW TO USE - TADPro.txt')
under 'More detail'. Only the short parts are written here; the details stay in one place (gui_help)."""
from __future__ import annotations

import re

from . import gui_help as H

GROUPS = [
    ("start", "Getting started"),
    ("daily", "Everyday tasks"),
    ("results", "Understanding the results"),
    ("problems", "When something goes wrong"),
    ("expert", "Expert tools (teaching TADPro)"),
]

# more: (source, heading) pairs. source = START, STEPS.<key>, METRICS, GLOSSARY, TROUBLESHOOTING or FIELDS.<key>;
# heading = the ALL-CAPS heading of the section to show (None = all of it).
TOPICS: list[dict] = [
    # ------------------------------------------------------------------ getting started
    {"id": "what", "group": "start", "title": "What TADPro does", "icon": "home",
     "summary": "TADPro watches videos of the visual preference test: one tadpole in a dish, with the stimulus under a "
                "quarter of it. It measures what a person would score by hand: how much of the trial the tadpole "
                "spent in the stimulus quarter (the ROI), how often it went in, and how it swam.",
     "tips": ["The PI (preference index) is the share of the 15-minute trial spent in the ROI. 0.25 is chance, "
              "because the ROI is a quarter of the dish.",
              "Both tests: light vs dark (LvD, the ROI is the light quarter) and green vs light (GvL, the ROI is the "
              "green quarter). TADPro tells the test from the video by itself.",
              "Everything runs on this computer. No video or result is sent anywhere."],
     "more": [("START", "WHAT TADPRO DOES")]},
    {"id": "first", "group": "start", "title": "Your first time", "icon": "play", "go": ("home", "Go to Home"),
     "summary": "Run the demo once. It makes a pretend tadpole video, analyzes it and opens the results page, so you "
                "see what you will get before you use real videos.",
     "steps": ["Open Home.",
               "Check that the 'This computer' box says Ready. If it lists something to fix, see 'Common problems'.",
               "Click 'Run demo (simulated tadpole)'. Its results page opens after about 20 seconds.",
               "Rest the mouse on any button to see what it does. The Help button at the top right of each page "
               "explains that page."],
     "more": [("START", "FIRST TIME HERE?")]},
    {"id": "day", "group": "start", "title": "A normal day, start to finish", "icon": "chart",
     "summary": "Join the camera's pieces, analyze the videos, check the few moments the computer was unsure "
                "about, then compare groups in the results database.",
     "steps": ["Join video pieces: one named video per tadpole (only needed when the GoPro split the recordings "
               "into pieces).",
               "Analyze videos: choose the videos and click 'Analyze videos'. It takes about as long as the videos.",
               "Check unsure times: look at the short list of moments the computer had to guess, and click what the "
               "tadpole did.",
               "Results database: every analyzed trial is added by itself. Add information (group, drug ...) and "
               "make a report."],
     "more": [("START", "THE EVERYDAY WAY")]},
    {"id": "keys", "group": "start", "title": "Keyboard shortcuts", "icon": "tools",
     "summary": "Shortcuts for the things you do every day.",
     "rows": [["Ctrl+1 / 2 / 3 / 4", "Home / Join video pieces / Analyze videos / Results database"],
              ["F1", "Help for the page you are on"],
              ["Ctrl+F", "Find a trial (Results database) or search the Help"],
              ["Ctrl+A", "Select every trial shown in the table"],
              ["Ctrl+C", "Copy the selected trials, ready to paste into Excel or Prism"],
              ["Up / Down, Enter", "Results database: the previous / next trial; open its report"],
              ["Drag a heading / its edge", "Results database: move a column / make it wider or narrower "
                                            "(double-click the edge: fit); right-click a heading for more"],
              ["1 / 2 / 3, 0", "Check unsure times: in the ROI / outside the ROI / leave out; 0 = keep the "
                               "computer's result"],
              ["Arrow keys", "Check unsure times: previous / next stretch"],
              ["Esc", "Close a dialog or the help panel"]]},
    # ------------------------------------------------------------------ everyday tasks
    {"id": "join", "group": "daily", "title": "Join video pieces", "icon": "film", "go": ("join", "Open Join video pieces"),
     "summary": "A GoPro cuts each recording into pieces of about 4 GB (2 or 3 per trial). This joins each "
                "recording's pieces into one video named after the tadpole, compares it with them, and then deletes "
                "the pieces to free the space.",
     "steps": ["Open a session. The list shows every folder with camera pieces, and the camera's card while it is "
               "connected. 'Choose folder...' (or dropping a folder on the page) opens any other one.",
               "Compare each name with the whiteboard next to it (click the picture to see it larger, or at another "
               "moment), and correct it if needed. LvD or GvL in the name is what the video shows, so a session with "
               "both tests is named right.",
               "Click 'Join ... videos'. Uncheck 'Delete the camera pieces' first if you want to keep them."],
     "tips": ["A recording's pieces are deleted only after all of its joined video was compared with them and is "
              "exactly the same. If anything differs they stay, and the page says why. Pieces on the camera's card "
              "are never deleted.",
              "Recordings that were joined before are found by what is in the video, also when the joined video "
              "was moved to another drive. 'Check and delete joined pieces' frees the space of all of them at once.",
              "Check 'Analyze the joined videos right away' to start the analysis when the joining is done.",
              "From the camera's card: nothing has to be copied first. Type the session's name in 'Session name' (for "
              "example LabA-IVF559-564_LvD_12-30-24); the tadpoles' names follow from it.",
              "The camera can hang: the video then shows one still image for a while, or to the end (the GoPro HERO7 "
              "does this). TADPro looks for every such second in each joined video and says so in its row. The "
              "analysis does not count them, and a trial that lost more than 20 s in all is left out of group "
              "comparisons. If you can, test that tadpole again.",
              "You do not have to join before analyzing: the analysis joins a recording's pieces by itself. Joined "
              "videos are easier to keep, watch and share, and their names become the trial names."],
     "more": [("STEPS.join", None)]},
    {"id": "analyze", "group": "daily", "title": "Analyze videos", "icon": "play",
     "go": ("analyze", "Open Analyze videos"),
     "summary": "Choose a video or a folder of videos and click 'Analyze videos'. TADPro finds the tadpole in every "
                "frame, measures 1:00 to 16:00 of each video (the lab protocol) and opens a results page.",
     "steps": ["Drop a video or a folder of videos on the box, or use 'Choose a video...' / 'Choose a folder...'.",
               "Leave the dish diameter at 138 mm for the lab's standard dish (it only turns distances into mm).",
               "Results go to the project's results folder unless you click 'Change...'. Each run gets its own "
               "folder, named by date, test and videos.",
               "Click 'Analyze videos'. If it will take a while, TADPro says how long first.",
               "When it is done, the results page opens and each tadpole appears as a card under Results."],
     "tips": ["The progress has a row for each video: what is being done with it, how far it is, and its PI and "
              "preference as soon as it is measured ('to check': some moments need a look). Above them are the "
              "time left and when all of it will be done.",
              "Finding the tadpole is the slow part: about as long as the video (a 17-minute video takes about 20 "
              "minutes). Measuring takes about a minute per video.",
              "You can use the other pages meanwhile: the progress shows next to 'Analyze videos' on the left. "
              "The computer does not go to sleep while TADPro works (the screen may turn off), and TADPro's "
              "button on the taskbar flashes when a long job is done.",
              "'Stop' keeps the videos that are finished, and 'Continue' goes on where it stopped (on another day: "
              "analyze the same videos again).",
              "When it is done, the results stay on top: click a trial's name for its report. 'Analyze other "
              "videos' brings back the choice of videos.",
              "Nothing is ever written into your video folder, and every analyzed trial is added to the results "
              "database by itself."],
     "more": [("STEPS.quick", "WHAT HAPPENS"), ("STEPS.quick", "THE RESULTS")]},
    {"id": "review", "group": "daily", "title": "Check unsure times", "icon": "eye",
     "go": ("analyze", "Open Analyze videos"),
     "summary": "Sometimes the computer has to guess, for example when it loses the tadpole against the wall. Those "
                "moments are listed, longest first. You look at the pictures and click what the tadpole did; your "
                "answers then replace the guesses.",
     "steps": ["In Analyze videos, pick the run under Results and click 'Check unsure times'.",
               "Click a row and look at the pictures: just before, start, middle, just after, and the whole dish. "
               "The ROI is outlined in yellow.",
               "Click what the tadpole's head was doing: in the ROI (key 1), outside the ROI (2) or leave out (3), "
               "or keep the computer's result (0). The arrow keys move between rows.",
               "When you are done, click 'Use my decisions'. Only the tadpoles with new decisions are measured again "
               "(it says which ones and about how long it takes); the tracking is not repeated."],
     "tips": ["Each click is saved right away in times_to_check.xlsx in the run's folder.",
              "Not sure? 'Leave out' takes those seconds out of the ROI share instead of guessing.",
              "'Play in VLC' opens the video at that moment.",
              "TADPro also checks the video itself, once a second and without the tracking model. Seconds in which the "
              "camera hung (one still image; the GoPro HERO7 does this) are not counted, and a trial that lost more than "
              "20 s in all is left out of group comparisons. It follows a dish or camera that moved, and lists a light or "
              "color that changed, and seconds in which no tadpole-like shape lies under the track: look at those in "
              "the video.",
              "Drag a heading's right edge for a wider or narrower column (double-click: fit); click a heading again "
              "to sort the other way; drag the line between the list and the pictures for a wider list. They are "
              "kept for next time."],
     "more": [("STEPS.quick", "CHECKING THE TIMES THE COMPUTER WAS UNSURE ABOUT")]},
    {"id": "database", "group": "daily", "title": "Results database: find and label trials", "icon": "db",
     "go": ("database", "Open the Results database"),
     "summary": "Every analyzed trial is collected here, one row per trial, with its PI, preference class, swimming "
                "bouts and the information you add (group, drug, clutch ...).",
     "steps": ["Type in the search box to find trials; the LvD / GvL buttons show one test.",
               "Click a column heading to sort by it. Click a trial to see its heat map, swim path and measures; "
               "double-click opens its report.",
               "Set the columns as you like: drag a heading to move its column and its right edge to make it wider "
               "or narrower; right-click a heading to sort, fit or hide it. 'Columns...' makes any measure a column; "
               "'Column set' has ready-made sets (preference in detail, swimming, body size). The table keeps them.",
               "Compare: the summary row at the bottom gives each measure's mean ± SEM and lowest - highest for the "
               "trials shown (narrow them with LvD / GvL and the search box) or for the selected ones. 'Compare "
               "selected' puts 2 to 8 trials side by side, every measure in a row.",
               "To add information: select trials (Ctrl+click or Shift+click for several), click 'Add information "
               "to the selected trials...', and type a column name (for example group) and a value (for example "
               "control).",
               "To edit many at once: 'Edit all of it in Excel', save it there, then 'Read it back from Excel'."],
     "tips": ["What the trial names say (tadpole number, drug, before or after, social group, IVF or naturally "
              "mated) is filled in by itself.",
              "Ctrl+C copies the selected trials, ready to paste into Excel or Prism.",
              "'Take the selected trials out' deletes no results folder. Took out the wrong ones? Click 'Undo' in "
              "the message that appears: they come back with the information you typed."],
     "more": [("STEPS.database", "PAGE 1: THE TRIALS")]},
    {"id": "notes", "group": "daily", "title": "Notes on trials (anything not as usual)", "icon": "edit",
     "go": ("database", "Open the Results database"),
     "summary": "Write down what the numbers cannot show: a video cut off, the incubator door opened and light came "
                "in, a bump or noise, a tadpole that looked unwell. The note is kept with the trial and shows on its "
                "report pages.",
     "steps": ["In the Results database, click a trial: type in 'Your note' on the right. It is saved as you type.",
               "The buttons above the box add a ready-made line (for example 'Light leak (incubator door opened)'); "
               "add details after it, such as when it happened.",
               "Several trials at once (the same session): select them, type the note, and click 'Add to their "
               "notes'. It is added under each trial's own note; nothing is replaced.",
               "On the Analyze page, each tadpole card has '+ Note' too."],
     "tips": ["The tadpole's report page shows the note under its title, and the run's results page shows it under "
              "the trial's name. A page that is already open shows a new note after F5 (reload): no report has "
              "to be made again.",
              "Group reports and the plain report list the notes of the trials they include.",
              "A note never leaves a trial out of anything. To leave a trial out, use the 'exclude' column "
              "(type yes) - a decision for you to make.",
              "Notes are in the 'note' column of 'Edit all of it in Excel' and of the exported table, and they "
              "stay when TADPro is closed."]},
    {"id": "reports", "group": "daily", "title": "Reports (compare groups)", "icon": "chart",
     "go": ("reports", "Open the reports"),
     "summary": "A report compares groups of tadpoles (for example social groups, or before vs after a drug). You get "
                "a web page plus an Excel file with one row per tadpole, ready for graphs in Prism, Igor Pro or "
                "Excel.",
     "steps": ["Open the Results database and its 'Reports' page.",
               "Pick the test (LvD or GvL).",
               "Click 'Open' beside the report you want. Under its name you see when it was made. A report that has "
               "not been made yet has a 'Make report' button, and the round arrow beside 'Open' makes one again.",
               "For your own groups: add a column first (for example group = A or B), then use 'Your own "
               "comparison'.",
               "After adding or re-analyzing trials, or typing in information, there is nothing to do: TADPro makes "
               "the reports that are out of date again by itself, in the background."],
     "tips": ["Group values are mean ± SEM, as in the papers on this assay.",
              "TADPro checks whether each report was made from the database as it is now. The 'Reports' page, the "
              "Home page and the reports' start page ('Up to date?' column) say which are older. A note you write "
              "on a trial does not make a report old: the pages show notes without being made again.",
              "A report open in Excel waits until you close it. If you changed a report's Excel file, your version is "
              "first copied to 'Your edited copies' in the reports folder. To keep the reports as they are, uncheck "
              "'Keep them up to date automatically' at the top of 'Reports'.",
              "'Remake all reports' makes both tests' reports, the time course over the 15 minutes and the 'All "
              "data per tadpole' Excel files (a few minutes; keep working meanwhile). Your own selections stay as "
              "they were made.",
              "'Use only the trials I selected' makes the report from the trials selected in the table.",
              "A tadpole tested again (Trial 2 or later) is a repeat test, not a new tadpole.",
              "The report's tables: click a heading to sort, drag its edge for a wider or narrower column, "
              "right-click it to hide a column or copy the table for Excel, click a row to mark it. Longer tables "
              "have 'Find in this table'; a trial's report has 'Find a measure' in the bottom right corner.",
              "In the Excel files every heading has a filter button (sort or filter by any column), the headings "
              "stay in view, the PI has a bar from 0 to 1, and resting the mouse on a heading shows what it means."],
     "more": [("STEPS.database", "PAGE 2: REPORTS"), ("STEPS.database", "WHAT IS IN A REPORT")]},
    {"id": "plain", "group": "daily", "title": "A plain report for a few tadpoles", "icon": "report",
     "go": ("analyze", "Open Analyze videos"),
     "summary": "For up to 8 tadpoles: heat maps, swim paths, time in the ROI minute by minute and swimming "
                "measures, with axes in cm, mm per second and minutes. Good for showing someone what a few "
                "tadpoles did.",
     "steps": ["In Analyze videos, pick the run under Results.",
               "Click 'Plain report', choose up to 8 trials (Ctrl+click for several) and how to name them.",
               "Click 'Make report'. It opens when ready."],
     "more": [("FIELDS.plain_report", None)]},
    {"id": "backup", "group": "daily", "title": "Back up the results", "icon": "folder", "go": ("home", "Go to Home"),
     "summary": "TADPro copies the results, the results database, the trained models and the history of every change "
                "to the backup drive by itself: once a day, and soon after new results. Only new or changed files are "
                "copied, so it is quick after the first time.",
     "steps": ["Keep the backup drive plugged in. That is all: Home shows when the last backup was made.",
               "To make one right away, click 'Back up now' on Home.",
               "To use another drive or folder, click 'Change place…' on Home."],
     "tips": ["The videos are not in the backup: they are too large. After joining, once the camera pieces are "
              "deleted, the joined video is the only copy. Keep a second one on another drive.",
              "The database and your decisions on unsure times are also kept as dated copies (the folder 'Dated "
              "copies' on the backup drive), so an earlier state can be brought back.",
              "Nothing in the backup is ever deleted, and you can keep working while it runs."],
     "more": [("FIELDS.home_backup", None)]},
    # ------------------------------------------------------------------ understanding the results
    {"id": "pi", "group": "results", "title": "The PI and the ROI", "icon": "chart",
     "summary": "The PI (preference index) is the share of the trial the tadpole's head was in the ROI, the stimulus "
                "quarter of the dish. 0.25 is chance; higher means it prefers the stimulus, lower means it avoids "
                "it.",
     "tips": ["The trial is 1:00 to 16:00 of the video (15 minutes), as in the hand scoring.",
              "Light vs dark: the ROI is the light quarter. Green vs light: the ROI is the green quarter.",
              "'ROI time is UNCERTAIN' on a results page means the computer lost the tadpole long enough to change "
              "the PI noticeably: use 'Check unsure times' for that run."],
     "more": [("METRICS", "WHAT THE MAIN MEASURES MEAN")]},
    {"id": "classes", "group": "results", "title": "Preference classes", "icon": "chart",
     "summary": "Each tadpole gets a class from its PI. 'Indifferent' (0.20 to 0.30) means it cannot be told from "
                "chance.",
     "table": [["Class", "Light vs dark (LvD)", "Green vs light (GvL)"],
               ["extreme avoider", "0.07 or less", "0.06 or less"],
               ["avoider", "below 0.20", "below 0.20"],
               ["indifferent", "0.20 to 0.30", "0.20 to 0.30"],
               ["preferrer", "above 0.30", "above 0.30"],
               ["extreme preferrer", "0.78 or more", "0.61 or more"]],
     "tips": ["The extreme limits are those of Barrus et al. 2026 and differ by test, because the green preference "
              "is weaker than the light one.",
              "Being extreme is a result, never a reason to leave a tadpole out."],
     "more": [("STEPS.database", "THE PREFERENCE CLASSES (FIXED)")]},
    {"id": "bouts", "group": "results", "title": "Swimming bouts and how it swam", "icon": "play",
     "summary": "A swimming bout is one stay in the ROI, from going in to coming out, as in the lab's hand scoring. "
                "Every entry counts, even a very short one. TADPro also measures how the tadpole swam: speed, time "
                "near the wall, starts after a stop, and turning.",
     "tips": ["A swim start is something else: each time the tadpole starts swimming after a stop.",
              "Tadpoles are compared in mm and mm per second, on the dish's own scale. Body lengths per second "
              "(BL/s), from each tadpole's own length in its video, set when it counts as swimming or still."],
     "more": [("METRICS", "SWIMMING"), ("METRICS", "STALLING / HOVERING"), ("METRICS", "TURNING"),
              ("METRICS", "HEAD AND TAIL")]},
    {"id": "words", "group": "results", "title": "Words and column names", "icon": "file",
     "summary": "What the abbreviations and column names in the results mean. Type a name in the search box above "
                "to find it.",
     "more": [("GLOSSARY", None)], "open": True},
    # ------------------------------------------------------------------ problems
    {"id": "problems", "group": "problems", "title": "Common problems", "icon": "help",
     "summary": "Most problems are a drive that is not plugged in, or an Excel file that is still open. Find the "
                "message you saw below.",
     "more": [("TROUBLESHOOTING", None), ("STEPS.quick", "IF SOMETHING GOES WRONG")], "open": True},
    {"id": "faq", "group": "problems", "title": "Common questions", "icon": "help",
     "summary": "Short answers to what people ask most.",
     "qa": [["How long does an analysis take?",
             "About as long as the videos: finding the tadpole takes about 20 minutes for a 17-minute video, "
             "measuring about a minute per video. Before a long run TADPro says how long."],
            ["Can I stop and go on later?",
             "Yes. 'Stop' keeps the videos that are finished. 'Continue' (or analyzing the same videos again) goes on where "
             "it stopped."],
            ["Where are my results?",
             "In the results folder (the project's 'results' folder unless you chose another), one folder per run, "
             "named by date, test and videos. In Analyze videos, the Results list shows them and 'Folder' opens "
             "one."],
            ["Which test is my video?",
             "TADPro tells it from the dish by itself; the results say LvD (light vs dark) or GvL (green vs light)."],
            ["Does anything leave this computer?",
             "No. Videos, tracking and results stay on this computer and on the drives you choose."],
            ["A tadpole is an 'extreme' preferrer or avoider. Should I leave it out?",
             "No. Extreme is a result: it says the tadpole is unusual among normal tadpoles."],
            ["Can I still use the old window?",
             "Yes. 'Expert tools' (bottom left) opens the classic window with all its tabs."]]},
    # ------------------------------------------------------------------ expert tools
    {"id": "x-label", "group": "expert", "title": "Label frames (SLEAP)", "icon": "tools",
     "go": ("expert", "Open the expert tools"),
     "summary": "Only needed to make a better tracking model: you mark the tadpole's eyes, gut and tail on chosen "
                "frames in SLEAP.",
     "more": [("STEPS.label", None)]},
    {"id": "x-train", "group": "expert", "title": "Train a tracking model", "icon": "tools",
     "go": ("expert", "Open the expert tools"),
     "summary": "Turns labeled frames into a new tracking model."
                " A new model is used only when it is as good or better "
                "on the hand-scored videos.",
     "more": [("STEPS.train", None)]},
    {"id": "x-track", "group": "expert", "title": "Track videos step by step", "icon": "tools",
     "go": ("expert", "Open the expert tools"),
     "summary": "Find the tadpole in videos without measuring yet, for example with another model.",
     "more": [("STEPS.track", None)]},
    {"id": "x-arena", "group": "expert", "title": "Dish and stimulus zones", "icon": "tools",
     "go": ("expert", "Open the expert tools"),
     "summary": "Check, or fix by hand, where TADPro found the dish wall and the ROI. Analyze videos finds them by "
                "itself.",
     "more": [("STEPS.arena", None)]},
    {"id": "x-analyze", "group": "expert", "title": "Analyze step by step", "icon": "tools",
     "go": ("expert", "Open the expert tools"),
     "summary": "Measure tracks you already have, with other settings or a trial sheet.",
     "more": [("STEPS.analyze", None)]},
]

# the Help button of each page opens this topic
PAGE_TOPIC = {"start": "what", "home": "first", "join": "join", "quick": "analyze", "analyze": "analyze",
              "review": "review", "database": "database", "reports": "reports", "help": "what"}


def source_text(source: str) -> str:
    """The guide text named by `source`: START, STEPS.<key>, METRICS, GLOSSARY, TROUBLESHOOTING or FIELDS.<key>."""
    name, _, key = source.partition(".")
    if name == "STEPS":
        return H.STEPS[key]
    if name == "FIELDS":
        return H.FIELDS[key]
    return getattr(H, name)


def _is_heading(line: str) -> bool:
    s = line.strip()
    return bool(s) and s.upper() == s and any(c.isalpha() for c in s) and len(s) < 90 and not s.startswith("-")


def section(text: str, heading: str | None) -> str:
    """The part of `text` under the ALL-CAPS line `heading` (up to the next one); all of it for None."""
    if heading is None:  # all of it, without its title line (the topic has its own)
        first, _, rest = text.lstrip("\n").partition("\n")
        return rest if re.match(r"[A-Z0-9 /&-]{6,}(\b|:)", first) else text
    lines = text.split("\n")
    for i, line in enumerate(lines):
        if line.strip() == heading:
            j = next((k for k in range(i + 1, len(lines)) if _is_heading(lines[k])), len(lines))
            return "\n".join(lines[i + 1:j]).strip("\n")
    raise KeyError(f"no heading {heading!r}")


def check_topics() -> list[str]:
    """Problems in TOPICS (a missing section, a page topic that does not exist): [] when all is well."""
    bad, ids = [], {t["id"] for t in TOPICS}
    groups = {g for g, _ in GROUPS}
    for t in TOPICS:
        if t["group"] not in groups:
            bad.append(f"{t['id']}: group {t['group']}")
        for src, head in t.get("more", []):
            try:
                if not section(source_text(src), head).strip():
                    bad.append(f"{t['id']}: {src} {head} is empty")
            except (KeyError, AttributeError) as e:
                bad.append(f"{t['id']}: {src} {head}: {e}")
    bad += [f"page {p}: {t}" for p, t in PAGE_TOPIC.items() if t not in ids]
    return bad


def title_case(head: str) -> str:
    """'THE PREFERENCE CLASSES (FIXED)' -> 'The preference classes (fixed)' (names kept, as in the page)."""
    from .webapp import _heading

    return _heading(re.sub(r"\s+", " ", head))
