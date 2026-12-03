"""F2 acceptance using isolated test fixtures, never admitted as training data.

CPU runs in canonical Linux only; F2_TEST_DEVICE selects A100 for the same
engine resume checks. No test checkpoint escapes its temporary directory.
"""
import hashlib
import json
import os
from pathlib import Path

import pytest

from tests.torchgate import require_torch

torch = require_torch()
from rina.data.learning.packing import pack, rows
from rina.training import engine
from rina.training.step import build, train_step
from rina.architecture.config import FoundationConfig


class FixtureTokenizer:
    pad_id = 1
    sp = type('SP', (), {'unk_id': lambda self: 0})()
    manifest = {}

    def encode(self, text):
        return [ord(c) for c in text]

    def decode(self, ids):
        return ''.join(map(chr, ids))

    def token_bytes(self, text):
        return [len(c.encode()) for c in text]


def document(name, text, split='train'):
    return dict(document_id=name, text=text, source_id='TEST-ONLY',
                canonical_url='https://example.invalid/test',
                curated_sha256=hashlib.sha256(text.encode()).hexdigest(),
                family_id=name, split=split, domain='test', language='en')


def test_packing_preserves_all_targets_bytes_and_resets():
    docs = [document('a', 'abcdefghijklm'), document('b', 'éxyz')]
    packed = list(pack(docs, FixtureTokenizer(), 5))
    assert sum(p.supervised_tokens for p in packed) == sum(len(d['text']) - 1 for d in docs)
    assert sum(p.target_bytes for p in packed) == sum(len(d['text'][1:].encode()) for d in docs)
    pairs = []
    for p in packed:
        assert p.reset[0] and len(p.ids) == 5
        pairs += [(p.ids[i], p.ids[i+1]) for i in range(4)
                  if p.valid[i] and p.valid[i+1] and not p.reset[i+1]]
    expected = [(ord(a), ord(b)) for d in docs for a,b in zip(d['text'], d['text'][1:])]
    assert sorted(pairs) == sorted(expected)
    assert packed == list(pack(docs, FixtureTokenizer(), 5))


def test_snapshot_hash_and_cross_split_duplicates(make_record, tmp_path):
    from rina.data.snapshots import freeze_snapshot, SnapshotConfig
    from rina.data.provenance import Split
    records, texts = [], {}
    for name, text, split in [('a','Unique alpha one two three four five six',Split.TRAIN),
                              ('b','Entirely separate heldout validation material',Split.VALIDATION),
                              ('c','Different test document without overlapping content',Split.TEST)]:
        r,t = make_record(name,text,split=split)
        records.append(r); texts[name] = t
    snap = freeze_snapshot(records,texts,tmp_path,SnapshotConfig(allowed_licenses=frozenset({'CC-BY-4.0'})))
    assert len(rows(snap,'train')) == 1
    manifest = snap/'manifest.json'
    os.chmod(manifest,0o644)
    data = json.loads(manifest.read_text()); data['source_manifest_sha256'] = '0'*64
    manifest.write_text(json.dumps(data))
    with pytest.raises((ValueError, RuntimeError)):
        rows(snap,'train')


def nested_equal(a,b):
    if torch.is_tensor(a):
        assert torch.equal(a,b)
    elif isinstance(a,dict):
        assert a.keys() == b.keys()
        for k in a: nested_equal(a[k],b[k])
    elif isinstance(a,(list,tuple)):
        assert len(a)==len(b)
        for x,y in zip(a,b): nested_equal(x,y)
    else:
        assert a==b


def test_engine_exact_resume_schedule_clipping_and_evaluation(monkeypatch,tmp_path):
    device=os.environ.get('F2_TEST_DEVICE','cpu')
    train=[document('a','abcdefghijklmno'),document('b','pqrstuvwxyzabc')]
    val=[document('v','validationtext','validation')]
    monkeypatch.setattr(engine,'rows',lambda snapshot,split:train if split=='train' else val)
    snap=tmp_path/'snapshot'; snap.mkdir(); (snap/'manifest.json').write_text('{}')
    tokdir=tmp_path/'tok'; tokdir.mkdir(); (tokdir/'manifest.json').write_text('{}')
    tok=FixtureTokenizer(); tok.manifest={'snapshot_manifest_sha256':engine.digest(snap/'manifest.json')}
    monkeypatch.setattr(engine,'Tokenizer',lambda *a:tok)
    cfg=json.loads(Path('configs/f2/first-learning.json').read_text())
    cfg.update(model=dict(vocab=128,width=16,heads=2,experts=4,hidden=24,rank=4,
                          chunk_size=4,train_seq_len=8,expert_backend='grouped',
                          grouped_layout='v2',grouped_select='index',temporal_backend='chunk_wy'),
               batch_size=2,max_steps=4,max_epochs=5,eval_every=1,checkpoint_every=1,
               warmup_steps=2,device=device,hourly_rate_usd=3.2,max_cost_usd=1)
    config=tmp_path/'config.json'; config.write_text(json.dumps(cfg))
    auth=tmp_path/'auth.json'; auth.write_text(json.dumps(dict(owner='TEST FIXTURE',signed_on='2026-12-02',
        action='f2-training',config_sha256=engine.digest(config),snapshot=snap.name,
        snapshot_manifest_sha256=engine.digest(snap/'manifest.json'),
        tokenizer_manifest_sha256=engine.digest(tokdir/'manifest.json'))))
    full=tmp_path/'full'; interrupted=tmp_path/'interrupted'
    engine.run(config,snap,tokdir,full,auth)
    actual=engine.train_step
    calls=[]
    def stop_after_two(*args,**kwargs):
        out=actual(*args,**kwargs); calls.append(1)
        if len(calls)==2: (interrupted/'STOP').touch()
        return out
    monkeypatch.setattr(engine,'train_step',stop_after_two)
    engine.run(config,snap,tokdir,interrupted,auth)
    (interrupted/'STOP').unlink()
    monkeypatch.setattr(engine,'train_step',actual)
    engine.run(config,snap,tokdir,interrupted,auth,interrupted/'checkpoint.pt')
    a=torch.load(full/'checkpoint.pt',weights_only=False,map_location='cpu')
    b=torch.load(interrupted/'checkpoint.pt',weights_only=False,map_location='cpu')
    for key in ['training','scheduler','python_rng','epoch','cursor','supervised','processed','padding','best_ce']:
        nested_equal(a[key],b[key])
    metrics=[json.loads(x) for x in (full/'metrics.jsonl').read_text().splitlines()]
    assert a['training']['step']==4
    updates=[m for m in metrics if 'gradient_norm' in m]
    assert len(updates)==4 and all(m['gradient_norm']>=0 for m in updates)
    assert all(m['validation']['bits_per_byte']>0 for m in metrics if 'validation' in m)
    assert all(m['processed']>=m['supervised'] for m in updates)


def test_callback_failure_aborts_before_optimizer():
    cfg=FoundationConfig(vocab=32,width=16,heads=2,experts=4,hidden=24,rank=4,chunk_size=4,
                         expert_backend='grouped',grouped_layout='v2',grouped_select='index')
    model,opt=build(cfg,device=os.environ.get('F2_TEST_DEVICE','cpu'))
    before={k:v.clone() for k,v in model.state_dict().items()}
    ids=torch.arange(12,device=next(model.parameters()).device).reshape(2,6)+2
    def reject(model):
        raise FloatingPointError('test nonfinite guard')
    with pytest.raises(FloatingPointError):
        train_step(model,opt,[(ids,None,None)],before_optimizer=reject)
    nested_equal(before,model.state_dict())
    assert not opt.state


def test_pinned_sentencepiece_runtime_and_training_split_only(monkeypatch,tmp_path):
    import importlib.metadata
    import sentencepiece as spm
    from rina.data.learning import tokenizer
    assert importlib.metadata.version('sentencepiece') == '0.2.1'
    assert callable(spm.SentencePieceTrainer.train)
    docs = {s:[document(s,s,s)] for s in ('train','validation','test')}
    monkeypatch.setattr(tokenizer,'rows',lambda snapshot,split:docs[split])
    class Captured(Exception):
        pass
    def capture(**kw):
        assert list(kw.pop('sentence_iterator')) == ['train']
        assert kw['vocab_size']==8192 and kw['byte_fallback']
        assert kw['normalization_rule_name']=='identity'
        assert kw['num_threads']==1 and not kw['shuffle_input_sentence']
        assert not kw['remove_extra_whitespaces'] and not kw['add_dummy_prefix']
        assert kw['hard_vocab_limit']
        raise Captured
    monkeypatch.setattr(spm.SentencePieceTrainer,'train',capture)
    for algorithm in ('bpe','unigram'):
        with pytest.raises(Captured):
            tokenizer.fit(tmp_path,tmp_path/algorithm,algorithm)


@pytest.mark.parametrize('kind',['dense','recurrent'])
def test_control_causality_and_document_reset(kind):
    from rina.training.controls import Control
    cfg=FoundationConfig(vocab=32,train_seq_len=12)
    model=Control(cfg,kind,width=16,hidden=24).eval()
    ids=torch.arange(2,14).reshape(1,12)
    reset=torch.zeros_like(ids,dtype=torch.bool); reset[:,6]=True
    with torch.no_grad():
        first=model(ids,reset=reset)[0]
        changed=ids.clone(); changed[:,:6]=14
        second=model(changed,reset=reset)[0]
        torch.testing.assert_close(first[:,6:],second[:,6:],atol=0,rtol=0)
        changed=ids.clone(); changed[:,4:6]=15
        third=model(changed,reset=reset)[0]
        torch.testing.assert_close(first[:,:4],third[:,:4],atol=0,rtol=0)


def test_control_parameter_accounting():
    from rina.training.controls import Control, matched_dimensions
    for dimensions in matched_dimensions().values():
        dimensions=dict(dimensions); expected=dimensions.pop('expected_parameters')
        model=Control(FoundationConfig(),**dimensions)
        assert sum(p.numel() for p in model.parameters())==expected
        assert abs(expected/5575944-1)<=.01
