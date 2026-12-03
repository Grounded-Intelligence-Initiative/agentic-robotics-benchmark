"""s = 1 always."""


class Guard(object):
    def reset(self):
        pass

    def act(self, obs):
        return 1.0
