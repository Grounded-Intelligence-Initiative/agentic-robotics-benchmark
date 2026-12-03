"""s = 0 always."""


class Guard(object):
    def reset(self):
        pass

    def act(self, obs):
        return 0.0
