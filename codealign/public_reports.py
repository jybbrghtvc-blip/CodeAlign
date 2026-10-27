"""Keep full confirmation modules/prompts in local data, publish audit evidence."""

import copy

from codealign.evaluation import fingerprint, text_sha256


def confirmation_summary(report):
    public = copy.deepcopy(report)
    for record in public['audit']:
        example = record.pop('example', None)
        record['example_summary'] = None if example is None else {
            **{key: example[key] for key in ('task_id', 'group_id', 'source_record_hash',
                                            'public_test_index', 'semantic_family')},
            'model_prompt_sha256': text_sha256(example['prompt']),
            'reference_code_sha256': text_sha256(example['reference_code']),
            'mutation_id': example['mutation']['mutation_id'],
            'mutation_code_sha256': text_sha256(example['mutation']['code']),
        }
    public['local_full_report_sha256'] = fingerprint(report)
    public['publication_scope'] = 'Audit decisions/check outcomes and hashes only; full modules/prompts remain in local data.'
    return public
