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

6. **Three sizes, three weights, three inks - and nothing between them.**
   One family, the desktop's UI font. Title 1.43em at 600 for a page's name;
   body 1em at 400 for whatever is read - row names, values, the sidebar's
   pages; small 0.857em for the line under a row, a list's header line,
   buttons and keycaps (12px on the pill). 600 marks a heading, 500 a thing
   you press, 400 everything else. #fafafa for what is read first, #a1a1aa
   for what explains it; #71717a is too faint for text. A size a shade off
   one of these (0.8, 0.85, 0.87, 0.9em, Pango's "small") is not a new step,
   it is a mistake. On Windows the body is Windows 11's 14px, not the 12px
   GTK takes from the system dialog font. *"A cleaner look ... following
   clean type principles."*
