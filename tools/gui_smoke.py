import tkinter as tk
from types import SimpleNamespace
from src.gui import App
from src.images import ROOT, read_image
root=tk.Tk()
app=App(root)
root.update()
app.show_offline(read_image(ROOT/"references/betterroundstartui.png"))
root.update()
assert app.snapshot.result.state.name == "PRE_MATCH_START"
assert app.snapshot.minimap.ordered
app.begin_calibration()
root.update()
dialog = root.winfo_children()[-1]
for a,b in [((20,30),(100,100)),((190,40),(430,105)),((25,205),(110,360)),
            ((195,195),(440,345)),((75,50),(210,130)),((83,147),(226,275))]:
    dialog.click(0, SimpleNamespace(x=a[0], y=a[1]))
    dialog.click(1, SimpleNamespace(x=b[0], y=b[1]))
dialog.accept()
root.update()
assert app.fit is not None and app.fit.training_count == 4
app.save_diagnostic()
assert "Diagnostics saved" in app.status.get()
app.emergency()
assert "Emergency stop" in app.status.get()
app.close()
print("GUI startup, fixture rendering, six correspondence clicks, fit, evidence export and F8 handler passed")
