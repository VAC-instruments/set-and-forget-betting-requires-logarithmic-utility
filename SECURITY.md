# Security policy

## Report a vulnerability

Email akshay@vac.bio with "security" in the subject line. Please do not open a public
issue for a security problem.

Say which file and which commit are affected, what an attacker could do, and how to
reproduce the problem.

## Supported versions

Fixes go into the `main` branch. The paper folder pins the versions it was tested with.

## File and network access

The notebooks in the paper folder read files inside that folder and write figures, tables
and numbers into the same folder. Other than installing the folder's requirements, they
make no network requests. Neither does
`smoke_test.py`. Three scripts in `papers/set-and-forget-betting-requires-logarithmic-utility`
do. The script `data/fetch_data.py` downloads over HTTPS every public dataset that the
folder's studies read, except the HistData.com bars, which are downloaded by hand. It writes
the files read by the studies into `data/` and checks each against the data from which the
stored results were computed. The script
`reproduce/criteo_stream_facts.py` downloads a public dataset over HTTPS to a temporary
folder, checks its SHA-256 and deletes the download on exit. The script
`reproduce/universal_portfolio_regret.py` fetches two OpenML datasets through scikit-learn
when they are not already in `data/openml/`. The other scripts in `reproduce/` make no network requests; those that read data
read local files.
Installing the folder's requirements downloads packages from PyPI.
