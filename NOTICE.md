# Sources and attribution

## Training data

Original dataset: **DaLAJ-GED-SuperLim 2.0**, Elena Volodina and Yousuf Ali Mohammed, Språkbanken Text, University of Gothenburg. License: **Creative Commons Attribution 4.0 International**. DOI: https://doi.org/10.23695/kxvz-tx42 . Resource: https://sprakbanken.se/en/resources/dalaj-ged-superlim . The source archive SHA-256 is pinned in `settings.json`.

Reference: Volodina, E., Ali Mohammed, Y., Berdicevskis, A., Bouma, G., and Öhman, J. (2023). *DaLAJ-GED: a dataset for Grammatical Error Detection tasks on Swedish.* NLP4CALL 2023, pp. 94-101. https://aclanthology.org/2023.nlp4call-1.11/

Modifications: normalization; recoverable correction-group construction; removal of conflicting text labels, duplicates and cross-split related records; heuristic numeric targets; metadata minimization; and explicitly tagged synthetic corruptions of training sentences. The derived dataset remains CC BY 4.0. The source authors do not endorse this adaptation. Source learner-language annotations are binary, not continuous grammaticality ratings.

## Pretrained encoder

Publisher: **National Library of Sweden / KBLab**. Model: `KBLab/electra-small-swedish-cased-discriminator`, exact revision in `settings.json`. The task head is newly initialized; the registered experiments compare partial freezing with adapting every layer. Upstream model description: https://github.com/Kungbib/swedish-bert-models . Swedish pretraining background: Malmsten, M., Börjeson, L., and Haffenden, C. (2020). *Playing with Words at the National Library of Sweden - Making a Swedish BERT*. https://arxiv.org/abs/2007.01658 . ELECTRA architecture: Clark et al. (2020), https://arxiv.org/abs/2003.10555 .

KBLab's public publisher presentation describes its released Hugging Face models as CC0: https://archive.lr-coordination.eu/sites/default/files/Workshop%20No%204/5_B%C3%B6rjeson.pdf . The historical ELECTRA checkpoint does not contain a separate model-card license field; this provenance limitation is retained here rather than inventing one. The model is attributed to KBLab and no endorsement is implied. This project's code license does not replace upstream terms.

Larger-model pilot: `KBLab/bert-base-swedish-cased`, pinned revision `ce7c3424687f042f1320e0528293d492c82918c4`. Its publisher model card states CC0-1.0: https://huggingface.co/KBLab/bert-base-swedish-cased . The pilot uses a smaller CPU budget; its outcome is not an equal-budget architecture comparison.

## Assignment compatibility

Task and evaluation harness: https://github.com/nicher92/swedish_correctness_classifier . Its pinned public evaluation files are downloaded separately and are not redistributed as training data. The assignment's published baseline numbers are external reference figures, not experiments performed by this project. No organizer test labels are used for model training or checkpoint selection.
