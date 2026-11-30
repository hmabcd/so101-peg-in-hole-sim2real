from common.observations import ObservationBuilder
from sim.env_insert import InsertEnv


def test_spaces_match_the_real_rig():
    env = InsertEnv()
    assert env.action_space.n == 4
    assert env.observation_space.shape == (ObservationBuilder(env.cfg).size,)
