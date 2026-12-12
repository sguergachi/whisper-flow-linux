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

4. **One line per row: its name.** No subtitle, no hint under it, not even
   mid-download or before anything is set up. Sizes, memory figures and
   explanations go in the row's tooltip; progress goes in the slot.
   *"Noisy, busy." "Remove the sub titles." "Simpler please."*

5. **Nothing changes the window's size or moves a row's contents.** A state
   change swaps what is in a slot of fixed size. *"Lengthen the window size
   randomly."*
