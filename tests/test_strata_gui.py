"""Strata settings UI regression coverage with isolated application settings."""
from pathlib import Path
import ctypes
import os
import tempfile
import tkinter as tk
from tkinter import ttk, font
import unittest
from unittest import mock

from PIL import ImageGrab
import media_caption_core as core
import media_caption_tool_v3 as gui
from test_media_caption_strata import model_files


class EmptySecrets(core.SecretStore):
    def get(self): return ""
    def set(self, value): pass


class StrataGuiTests(unittest.TestCase):
    def test_only_strata_download_guide_and_contextual_sampling_presets(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            store = core.SettingsStore(path / "settings.json", path / "legacy.json", EmptySecrets())
            settings = store.load()
            settings["local_runtime"] = "huggingface"
            store.save(settings)
            root = tk.Tk()
            app = gui.CaptionApp(root, store, show_splash=False)
            try:
                app.show_workspace()
                root.geometry("1366x768+10+10")
                app.backend_var.set("local")
                app._backend_changed()
                root.update()
                self.assertEqual("strata", app.local_runtime_var.get())
                self.assertEqual((gui.LOCAL_RUNTIME_LABELS["strata"],), tuple(app.local_runtime_box.cget("values")))
                self.assertFalse(hasattr(app, "system_cloud_sources_frame"))
                self.assertEqual(3, len(app.strata_model_cards))
                with mock.patch.object(gui.webbrowser, "open") as browser:
                    for button in app.strata_model_download_buttons:
                        button.invoke()
                self.assertEqual(6, browser.call_count)
                self.assertTrue(all("strata-engine/Qwen4-35B-A3B-Strata" in call.args[0] for call in browser.call_args_list))
                app.sampling_preset_var.set("Qwen4 官方 · 开思考")
                app.apply_sampling_preset()
                self.assertEqual("high", app._strata_options()["reasoning_effort"])
                self.assertEqual(20, app._sampling_values(strict=True)["top_k"])
                app.top_k_var.set("64.5")
                with self.assertRaises(ValueError):
                    app._sampling_values(strict=True)
                self.assertEqual("64.5", str(root.getvar(app.top_k_var._name)))
                app.sampling_preset_var.set("稳定标注")
                app.apply_sampling_preset()
                for panel in app.strata_sampling_frames:
                    self.assertEqual("pack", panel.winfo_manager())
                app.backend_var.set("api")
                app.provider_label_var.set(core.API_PROVIDERS["moonshot"].label)
                app._provider_changed()
                app._backend_changed()
                self.assertNotIn("Qwen4 官方 · 开思考", app.sampling_preset_box.cget("values"))
                before = app.temperature_var.get()
                app.sampling_preset_var.set("稳定标注")
                app.apply_sampling_preset()
                self.assertEqual(before, app.temperature_var.get())
                self.assertEqual(1600, app.max_tokens_var.get())
                self.assertIn("服务端固定", app.sampling_recommendation_var.get())
                for panel in app.strata_sampling_frames:
                    self.assertEqual("", panel.winfo_manager())
                app.randomize_sampling_seed()
                self.assertGreater(int(app.seed_var.get()), 0)
            finally:
                app.close()

    def test_both_workspaces_share_strata_settings_and_switch_back_to_api(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            options = model_files(path)
            store = core.SettingsStore(path / "settings.json", path / "legacy.json", EmptySecrets())
            root = tk.Tk()
            app = gui.CaptionApp(root, store, show_splash=False)
            dialog = None
            try:
                app.show_workspace()
                root.geometry("1366x768+10+10")
                app.backend_var.set("local")
                app.local_runtime_label_var.set(gui.LOCAL_RUNTIME_LABELS["strata"])
                app._single_local_runtime_changed()
                root.update()
                self.assertEqual("strata", app.local_runtime_var.get())
                self.assertEqual(40, app.top_k_var.get())
                for box in (app.local_runtime_box, app.single_compact_runtime_box):
                    self.assertIn(gui.LOCAL_RUNTIME_LABELS["strata"], box.cget("values"))
                    self.assertNotIn(gui.LOCAL_RUNTIME_LABELS["lmstudio"], box.cget("values"))
                    self.assertNotIn(gui.LOCAL_RUNTIME_LABELS["llamacpp"], box.cget("values"))
                for panel in app.strata_panels:
                    self.assertEqual("pack", panel.winfo_manager())
                self.assertEqual("", app.local_model_entry.master.winfo_manager())
                self.assertEqual("", app.single_compact_local_model_entry.master.winfo_manager())

                for key, value in options.items():
                    app.strata_vars[key].set(value)
                dialog = app.open_strata_config()
                dialog.qianyi_strata_vars["model_path"].set("cancelled-draft.strata")
                dialog.destroy()
                self.assertEqual(options["model_path"], app.strata_vars["model_path"].get())
                app._save_workspace_settings()
                self.assertEqual(options["vision_path"], store.load()["strata_options"]["vision_path"])

                app.provider_label_var.set(core.API_PROVIDERS["custom"].label)
                app.backend_var.set("api")
                app._backend_changed()
                app._provider_changed()
                root.update()
                self.assertEqual("pack", app.endpoint_row.winfo_manager())
                self.assertEqual(0, float(app.sampling_control_keys["top_k"].cget("from")))
                self.assertEqual("", app.local_model_entry.master.winfo_manager())
                for panel in app.strata_panels:
                    self.assertEqual("", panel.winfo_manager())
            finally:
                if dialog is not None and dialog.winfo_exists():
                    dialog.destroy()
                app.close()

    def test_day_night_main_single_and_config_controls_fit(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            store = core.SettingsStore(path / "settings.json", path / "legacy.json", EmptySecrets())
            root = tk.Tk()
            app = gui.CaptionApp(root, store, show_splash=False)
            dialog = None
            captures = os.environ.get("STRATA_UI_CAPTURE_DIR")
            def capture(name, window):
                if captures:
                    destination = Path(captures)
                    destination.mkdir(parents=True, exist_ok=True)
                    root.update()
                    hwnd = ctypes.windll.user32.GetAncestor(window.winfo_id(), 2)
                    image = ImageGrab.grab(window=hwnd)
                    image.save(destination / (name + ".png"))
                    image.close()
            try:
                app.show_workspace()
                root.geometry("1366x768+10+10")
                app.backend_var.set("local")
                app.local_runtime_var.set("strata")
                app._backend_changed()
                for theme in ("day", "night"):
                    app._set_theme(theme)
                    for page, show in (("main", app.show_workspace), ("single", app.show_single_reverse)):
                        show()
                        root.update()
                        for button in app.strata_action_buttons:
                            if button.winfo_ismapped():
                                button_font = ttk.Style().lookup(button.cget("style") or "TButton", "font")
                                measured = font.Font(root=root, font=button_font).measure(button.cget("text"))
                                self.assertGreaterEqual(button.winfo_width(), measured + 8)
                        capture(page + "-" + theme, root)
                        canvas = app.left_platform_canvas if page == "main" else app.single_settings_canvas
                        canvas.yview_moveto(0.45)
                        root.update()
                        capture(page + "-sampling-" + theme, root)
                        canvas.yview_moveto(1)
                        root.update()
                        capture(page + "-sampling-bottom-" + theme, root)
                    dialog = app.open_strata_config()
                    root.update()
                    self.assertLessEqual(dialog.winfo_height(), root.winfo_screenheight() - 60)
                    capture("config-" + theme, dialog)
                    for child in dialog.qianyi_strata_body.winfo_children():
                        if isinstance(child, ttk.Entry) and not isinstance(child, ttk.Combobox):
                            self.assertGreater(child.winfo_width(), 220)
                    save = dialog.qianyi_strata_save_button
                    self.assertTrue(save.winfo_ismapped())
                    self.assertLessEqual(save.winfo_rooty() + save.winfo_height(), dialog.winfo_rooty() + dialog.winfo_height())
                    dialog.destroy()
                    app.show_system_info()
                    root.update()
                    app.system_info_canvas.yview_moveto(0.32)
                    root.update()
                    capture("system-models-" + theme, root)
            finally:
                if dialog is not None and dialog.winfo_exists():
                    dialog.destroy()
                app.close()


if __name__ == "__main__":
    unittest.main()
