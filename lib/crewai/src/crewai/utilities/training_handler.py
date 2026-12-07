from collections.abc import Callable
import os
import pickle
from typing import Any

from crewai_core.lock_store import lock as store_lock

from crewai.utilities.file_handler import PickleHandler


class CrewTrainingHandler(PickleHandler):
    def save_trained_data(self, agent_id: str, trained_data: dict[str, Any]) -> None:
        """Save the trained data for a specific agent.

        Args:
            agent_id: The ID of the agent.
            trained_data: The trained data to be saved.
        """
        data = self.load()
        data[agent_id] = trained_data
        self.save(data)

    def append(self, train_iteration: int, agent_id: str, new_data: Any) -> None:
        """Append new training data for a specific agent and iteration.

        Args:
            train_iteration: The training iteration number.
            agent_id: The ID of the agent.
            new_data: The new training data to append.
        """
        data = self.load()
        if agent_id not in data:
            data[agent_id] = {}
        data[agent_id][train_iteration] = new_data
        self.save(data)

    def clear(self) -> None:
        """Clear the training data by removing the file or resetting its contents."""
        if os.path.exists(self.file_path):
            self.save({})

    def _update_in_one_hold(
        self, update: Callable[[dict[str, Any]], dict[str, Any] | None]
    ) -> None:
        """Load, change and save the file within one hold of its store lock.

        ``update`` gets the loaded data and returns the data to save, or ``None``
        to leave the file as it is. Inside the hold the file is read and written
        directly: taking the store lock again on the same thread would wait for
        this hold itself.

        Args:
            update: Called once with the loaded data, while the lock is held.
        """
        with store_lock(f"file:{os.path.realpath(self.file_path)}"):
            data: Any = {}
            if os.path.exists(self.file_path):
                try:
                    with open(self.file_path, "rb") as file:
                        data = pickle.load(file)  # noqa: S301
                except (FileNotFoundError, EOFError):
                    data = {}
            changed = update(data or {})
            if changed is not None:
                with open(self.file_path, "wb") as file:
                    pickle.dump(obj=changed, file=file)
