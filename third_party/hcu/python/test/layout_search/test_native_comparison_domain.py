from _support import load_package
load_package()
from copy import deepcopy
import unittest
from cost_model_ttgir.scoring import comparison_domain
from cost_model_ttgir.storage import identity


class ComparisonDomainTests(unittest.TestCase):
    def term(self):
        return {'kind':'source_proven_common_work','identity':'complete-omitted-work-and-effects-hash',
            'interpretation':'unpriced additive term, not zero',
            'proof':{'compiler_state_sources':[{'source':'/prepared/A.json','sha256':'A','original_source':'variant-A'}],
                     'serial_default_stream_required':True}}
    def test_same_proved_common_work_is_not_split_by_provenance_witness(self):
        a=self.term();b=deepcopy(a);b['proof']['compiler_state_sources']=[{'source':'/relocated/A.json','sha256':'A','original_source':'variant-B'}]
        self.assertEqual(comparison_domain([a]),comparison_domain([b]))
        self.assertNotEqual(a,b) # retain all original evidence; no source rewritten
    def test_different_omitted_work_or_effect_extent_remains_incomparable(self):
        a=self.term();b=deepcopy(a);b['identity']='different-code-shape-or-effect-hash'
        self.assertNotEqual(comparison_domain([a]),comparison_domain([b]))
    def test_launch_domain_is_unchanged_and_unequal_counts_do_not_mix(self):
        launch={'kind':'uncalibrated_serial_launch','count':1,'interpretation':'shared offset only for equal launch contracts'}
        self.assertEqual(comparison_domain([launch]),identity([launch]))
        b=dict(launch,count=2)
        self.assertNotEqual(comparison_domain([launch]),comparison_domain([b]))
    def test_future_unknown_terms_are_not_weakened(self):
        a={'kind':'future_cost_contract','proof':{'x':1}};b={'kind':'future_cost_contract','proof':{'x':2}}
        self.assertNotEqual(comparison_domain([a]),comparison_domain([b]))
    def test_additional_semantic_flags_are_still_bound(self):
        a=self.term();b=deepcopy(a);b['execution_scope']='different'
        self.assertNotEqual(comparison_domain([a]),comparison_domain([b]))

    def test_different_evidence_contents_remain_incomparable(self):
        a=self.term();b=deepcopy(a);b['proof']['compiler_state_sources'][0]['sha256']='different'
        self.assertNotEqual(comparison_domain([a]),comparison_domain([b]))
    def test_evidence_order_is_not_work_order_but_multiplicity_is_bound(self):
        a=self.term();a['proof']['native_registry_sources']=[{'source':'first','sha256':'first'},{'source':'second','sha256':'second'}]
        b=deepcopy(a);b['proof']['native_registry_sources'].reverse()
        self.assertEqual(comparison_domain([a]),comparison_domain([b]))
        b['proof']['native_registry_sources'].append(b['proof']['native_registry_sources'][0])
        self.assertNotEqual(comparison_domain([a]),comparison_domain([b]))
    def test_unbound_provenance_is_not_silently_discarded(self):
        a=self.term();a['proof']['compiler_state_sources']=[{'source':'unbound-A'}]
        b=deepcopy(a);b['proof']['compiler_state_sources']=[{'source':'unbound-B'}]
        self.assertNotEqual(comparison_domain([a]),comparison_domain([b]))
    def test_cache_serial_and_specialization_semantics_remain_bound(self):
        for field,value in [('serial_default_stream_required',False),('cache_boundary_assumption','different'),('selected_compiler_constants',{'SPLIT_K':4})]:
            a=self.term();b=deepcopy(a);b['proof'][field]=value
            self.assertNotEqual(comparison_domain([a]),comparison_domain([b]))


if __name__=='__main__':unittest.main()
