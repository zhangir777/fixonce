import pytest

from fixonce.brains import RuleBrain
from fixonce.desk import Desk
from fixonce.memory import LocalMemory
from fixonce.world import load_tickets


@pytest.fixture
def desk():
    return Desk(LocalMemory(), load_tickets(), RuleBrain)
