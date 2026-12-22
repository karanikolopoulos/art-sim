# Feature pipeline

Downloads OLGA and the artist metadata, and builds the graph and its splits into `data/`.
Commands run from the repository root.

The pipeline is three [DVC](https://dvc.org) stages in `dvc.yaml`:

1. `download`: the OLGA files, pinned to a commit.
2. `fetch`: the artist metadata, pinned to a commit of
   [olga-musicbrainz](https://huggingface.co/datasets/chriskara/olga-musicbrainz) on Hugging Face.
3. `process`: the graph and its splits, which training reads from `data/processed`.

DVC reruns only the stages whose inputs changed, and `dvc.lock` records what each produced, so a git commit pins its
data.

```bash
uv run poe data            # build what is missing or out of date
uv run poe data process    # up to one stage
uv run poe data pull       # or download the data dvc.lock names from the Azure remote
uv run poe data push       # upload newly built data
```

The remote is the `dvc` container in the AzureML workspace's storage account. Pulling and pushing needs a login and the
Storage Blob Data Contributor role:

```bash
az login
uv run poe storage setup    # grant the role and create the container, once
uv run poe storage status   # check the role and list the stored files
```

`uv run data scrape` collects the artist metadata from MusicBrainz into `data/huggingface/`, in about 10 minutes. \
It is only needed to publish a new version of the dataset, whose commit then goes in `ARTISTS_COMMIT`.
