"""The Subtitle Agent page inside the real window: bind, review, export."""
from __future__ import annotations

import os

from PySide6.QtWidgets import QApplication, QScrollArea

from app.agent_controller import AgentController
from app.controller import ProjectController
from app.main_window import MainWindow
from app.views.agent import AgentSettingsDialog, AgentView
from core.agent.provider import FakeProvider
from core.agent.secrets import MemorySecrets

from agent_samples import ASS_SAMPLE


def make_agent(qapp, fake_runner, project_dir, tmp_path):
    controller = ProjectController(fake_runner, save_debounce_ms=10)
    controller.open_folder(str(project_dir))
    name = controller.names()[0]
    output = controller.output_path(name)
    os.makedirs(os.path.dirname(output), exist_ok=True)
    with open(output, "w", encoding="utf-8", newline="\n") as handle:
        handle.write(ASS_SAMPLE)
    agent = AgentController(
        controller, runner_factory=lambda _put: fake_runner,
        provider_factory=lambda connection, key: FakeProvider(),
        secrets_store=MemorySecrets(), settings_path=str(tmp_path / "agent-settings.json"),
        require_key=False)
    return controller, agent, name


def test_the_page_binds_and_reviews_a_source_without_the_agent(tmp_path, qapp, fake_runner, tmp_project):
    controller, agent, name = make_agent(qapp, fake_runner, tmp_project(fixture="slay"), tmp_path)
    view = AgentView(agent, animated=False)
    try:
        assert view.bind(name)
        assert agent.draft() is not None
        assert view.cues._model.rowCount() == 5
        assert "5 cues" in view.source_label.text()
        assert view.setup.isHidden()          # a source is already usable
        assert len(view.frame_strip.tiles) == 5
        view.inspector.tabs.item(1).click()
        scroll = view.inspector.pages.currentWidget()
        assert isinstance(scroll, QScrollArea)
        assert scroll.widget() is view.inspector.style_page
        assert view.inspector.style_alignment.currentData() == 2
        view.inspector.tabs.item(0).click()

        view.cues.set_filter("labels")
        assert view.cues._model.rowCount() == 3
        view.cues.set_filter("all")

        view.cues.select("c0001")
        assert view.inspector.editor.toPlainText() == "你好，世界"
        assert view.inspector.lock.isEnabled()
    finally:
        view.shutdown()
        agent.shutdown(0.2)
        controller.shutdown(0.2)


def test_editing_a_cue_updates_the_draft_and_a_lock_disables_the_editor(
        tmp_path, qapp, fake_runner, tmp_project):
    controller, agent, name = make_agent(qapp, fake_runner, tmp_project(fixture="slay"), tmp_path)
    view = AgentView(agent, animated=False)
    try:
        view.bind(name)
        view.cues.select("c0001")
        view.inspector.set_cue("c0001")
        view.inspector.editor.setPlainText("Hello")
        view.inspector._commit_text()
        assert agent.cue("c0001").text == "Hello"

        view.inspector.set_cue("c0002")
        view.inspector.lock.setChecked(True)
        qapp.processEvents()
        assert agent.cue("c0002").locked
        assert not view.inspector.editor.isEnabled()
    finally:
        view.shutdown()
        agent.shutdown(0.2)
        controller.shutdown(0.2)


def test_an_edit_is_committed_before_the_selection_moves(
        tmp_path, qapp, fake_runner, tmp_project):
    controller, agent, name = make_agent(qapp, fake_runner, tmp_project(fixture="slay"), tmp_path)
    view = AgentView(agent, animated=False)
    try:
        view.bind(name)
        view.cues.select("c0001")
        view.inspector.set_cue("c0001")
        view.inspector.editor.setPlainText("Typed just now")
        # no wait for the 450 ms debounce: the click must flush it
        view.cues.select("c0002")
        assert agent.cue("c0001").text == "Typed just now"
        assert view.inspector.editor.toPlainText() == "北门"
    finally:
        view.shutdown()
        agent.shutdown(0.2)
        controller.shutdown(0.2)


def test_export_writes_a_separate_agent_ass(tmp_path, qapp, fake_runner, tmp_project):
    controller, agent, name = make_agent(qapp, fake_runner, tmp_project(fixture="slay"), tmp_path)
    view = AgentView(agent, animated=False)
    try:
        view.bind(name)
        assert agent.export()
        path = agent.export_path()
        assert os.path.isfile(path)
        text = open(path, encoding="utf-8").read()
        assert text.startswith("[Script Info]") and "你好，世界" in text
        assert os.path.basename(path).endswith(".agent.zh.ass")
        assert agent.draft().exported_path == path
    finally:
        view.shutdown()
        agent.shutdown(0.2)
        controller.shutdown(0.2)


def test_the_settings_dialog_shows_the_default_preset_and_languages(
        tmp_path, qapp, fake_runner, tmp_project):
    controller, agent, _name = make_agent(qapp, fake_runner, tmp_project(fixture="slay"), tmp_path)
    try:
        dialog = AgentSettingsDialog(agent)
        try:
            assert dialog.preset_list.count() == 1
            assert dialog.target_lang.count() > 5
            assert dialog._current is not None
            assert dialog.endpoint.text().startswith("https://")
            assert "missing" in dialog.key_status.text()
            assert dialog.protocol.count() == 2
            assert dialog.protocol.currentData() == "openai"
            dialog.protocol.setCurrentIndex(1)
            connection = agent.settings().connection(dialog._current.connection_id)
            assert connection.protocol == "anthropic"
            assert "anthropic" in dialog.endpoint.placeholderText()
        finally:
            dialog.deleteLater()
    finally:
        agent.shutdown(0.2)
        controller.shutdown(0.2)


def test_the_window_opens_the_agent_on_a_selected_file(
        tmp_path, qapp, fake_runner, tmp_project):
    project_dir = tmp_project(fixture="slay")
    controller = ProjectController(fake_runner, save_debounce_ms=10)
    window = MainWindow(controller)
    try:
        window.open_folder(str(project_dir))
        name = controller.names()[0]
        output = controller.output_path(name)
        os.makedirs(os.path.dirname(output), exist_ok=True)
        with open(output, "w", encoding="utf-8", newline="\n") as handle:
            handle.write(ASS_SAMPLE)
        window.open_agent(name)
        assert window.agent_view is not None
        assert window.modes.currentWidget() is window.agent_view
        assert window.mode() == 0                         # Review, not Run
        assert window.agent_controller.name() == name
        window._leave_agent()
        assert window.modes.currentWidget() is window.review_area
    finally:
        window.close()
        QApplication.processEvents()