# Design rules

Rules for the settings window and anything else the app draws. Each one
came from a correction, and the quote after it is the complaint that started
it. A change that breaks one of these needs a reason better than the one the
rule was written against.

1. **Badges only for exceptions.** A badge marks something unusual, such as a
   warning. It never repeats normal state: no "GPU" on every row, no "in use"
   next to a check mark. *"Why is the pill here, why is it big, why is it
   small."*

2. **Row actions are icons in one fixed slot on the right.** Download,
   progress, stop and the chosen mark share that slot, at one size, so the
   right edges of every row line up. No action as a word. *"A text and not a
   icon."*

3. **A status never sits as a row inside a list of choices.** Say it once,
   beside the heading of the list it describes. *"Why is the engine there."*

4. **One line per row: its name - except a choice you compare.** A setting
   row has no subtitle and no hint under it; what it does goes in its
   tooltip. A model is chosen by comparing, so a model row carries what to
   compare it by, and no more: the name, with "Recommended" beside it in the
   quiet ink; one line of facts under it (what it understands, its size,
   and any exception, the warning first and in colour); and speed,
   accuracy and load - how heavy it is on the machine - as three meters
   in columns that line up down the list under their captions. A download's progress replaces the facts line in place.
   Memory figures stay in the tooltip. Never a third line. *"Noisy, busy."
   "Remove the sub titles." "Simpler please." - and then: "I don't
   understand why we removed good information from the model list."*

5. **Nothing changes the window's size or moves a row's contents.** A state
   change swaps what is in a slot of fixed size. *"Lengthen the window size
   randomly."*

6. **Contrast at the ends, quiet in the middle.** One family, the
   desktop's UI font, at the size the desktop sets it - never scaled up
   past it. The page's name is display: 2.14em at 700, tracked in
   (-0.03em): 1.71em was too quiet a top for the page, twice that
   (3.43em) too loud, and 2.57em still too big. Body, 1em at 400, is whatever is read - row names, values,
   the sidebar's pages. Small, 0.857em, is the line under a row, buttons
   and keycaps. A group's name is a label: small, 600, spaced capitals
   (+0.06em). 700 marks the page and the app's name, 600 a group, 500 a
   thing you press (a model, a button, a keycap), 400 everything else.
   #fafafa for what is read first, #a1a1aa for what explains it; #71717a
   is too faint for text. A size a shade off one of these (0.8, 0.85, 0.9em,
   Pango's "small") is not a new step, it is a mistake. *"A cleaner look
   ... following clean type principles."* - and then: *"Everything is way
   too big. I was looking for a bit more dynamic contrast in the type."*

7. **One column, wide margins.** Every page is set in the same column,
   504px (the cards' width), on an 8px grid, with at least 48px of empty
   space either side of it however narrow the window. A wider window
   widens the margins, never the rows. What goes in a row is written for
   that column: a line too long for it gets shorter words ("Processor
   only", "Needs GPU setup"), not a wider page. *"Every page the rows are
   just too wide. I think we need more margins."*

8. **On the pill, yellow and red mean the words may come back wrong.**
   Nothing else is a warning colour. A quiet voice that Boost voice is
   lifting is the boost doing its job, and the pill shows it in the
   settings' green (#4ade80), never in yellow or red; a loud room, a voice
   drowned by it, or a dead microphone still is. *"When the voice boost is
   active, don't make it red, make the HUD show green." "The red should
   only be used when the confidence level is low."*
   Behind the bars, in dark grey (#52525b), is what echo cancelling took
   out: each bar's shadow is as tall as the microphone was before
   cancelling, so only the part that was cancelled shows, and nothing
   shows when nothing was. It is never a colour: it is not a warning, and
   it must not compete with the voice in front of it. *"The canceled out
   would be dark gray bars showing behind."*
   With Boost voice on, the bars are drawn above the room rather than
   from silence: the room's own level sits flat, and a whisper stands most
   of the way up. A whisper the boost can hear has to look heard. *"I want
   to notice the waveforms getting bigger to show that it's hearing me
   clear."*
   The waveform glides: the row slides left at the recorder's steady pace
   on the display's own frame clock, the oldest bar shrinking out on the
   left as the newest grows in on the right, however unevenly the levels
   reach the pill. It never jumps a slot at a time. *"HUD animation needs
   to be butter smooth."* And it never stops while recording: time moves
   whether or not its level has arrived, so a late level's slot comes in
   as the last bar falling away, and the level grows into it when it
   lands. *"It shouldn't ever stop... the waveform should be on a
   continuous time."*
