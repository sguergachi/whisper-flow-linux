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
   and any exception, the warning first and in colour); and speed and
   accuracy as two meters in columns that line up down the list under
   their captions. A download's progress replaces the facts line in place.
   Memory figures stay in the tooltip. Never a third line. *"Noisy, busy."
   "Remove the sub titles." "Simpler please." - and then: "I don't
   understand why we removed good information from the model list."*

5. **Nothing changes the window's size or moves a row's contents.** A state
   change swaps what is in a slot of fixed size. *"Lengthen the window size
   randomly."*
