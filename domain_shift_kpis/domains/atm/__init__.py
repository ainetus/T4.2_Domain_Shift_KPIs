"""Air traffic management domain (BlueSky). Not implemented yet.

``make_env_pair``: two BlueSky environments with the same spaces, the shifted one
with other scenarios (traffic, wind); ``make_agent``: usually a ``FunctionalAgent``.
Metrics such as conflicts go in ``EvalResult.metrics``, higher is better.
"""


def make_env_pair(**kwargs):
    raise NotImplementedError("The ATM (BlueSky) domain is not implemented yet")


def make_agent(env_pair, train_kwargs=None, eval_kwargs=None, **kwargs):
    raise NotImplementedError("The ATM (BlueSky) domain is not implemented yet")
