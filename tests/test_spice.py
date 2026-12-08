import csv
import numpy as np
from coracam.spice import deck,parse_log,VoltageLUT

def test_deck():
    for tech in ('sram','reram'):
        t=deck(tech,8,2);assert t.count('\nXc')==8;assert '.meas tran e_pre' in t and '.meas tran ml_sample' in t and t.endswith('.end\n')
    t=deck('sram',4,0,enabled=False);assert 'Vpref prein 0 1.0' in t

def test_log(tmp_path):
    p=tmp_path/'a.log';p.write_text('\n'.join(f'{x}: expr={i+1}e-12 FROM 0 TO 1' for i,x in enumerate(['ml_sample','ml_pre','sense_sample','e_cell','e_pre','e_drv','e_sense'])),encoding='utf-16');assert parse_log(p)['e_sense']==7e-12

def test_lut(tmp_path):
    p=tmp_path/'lut.csv';p.write_text('tech,width,distance,ml_sample,vdd,temp,cv\n'+''.join(f'sram,4,{h},{1-h*.15},1,27,0\n' for h in range(5)))
    lut=VoltageLUT(p);h=np.arange(5);low=lut.lower(h,4,np.arange(1,5),np.random.default_rng(0));assert np.array_equal(low,h)


def test_crossing_timestamp(tmp_path):
    p = tmp_path / 'case.log'
    required = ('ml_sample', 'ml_pre', 'sense_sample', 'e_cell', 'e_pre', 'e_drv', 'e_sense')
    p.write_text('\n'.join(f'{name}: expr=1e-12' for name in required) +
                 '\neval_delay: V(ml)=0.5 AT 8.35633814902e-09\n')
    assert parse_log(p)['eval_delay'] == 8.35633814902e-9


def test_independent_lut(tmp_path):
    train, test = tmp_path / 'train.csv', tmp_path / 'test.csv'
    header = 'tech,width,distance,ml_sample,vdd,temp,cv,seed,sample_ns\n'
    train.write_text(header + ''.join(f'sram,4,{h},{1-h*.15},1,27,0,0,8.273\n' for h in range(5)))
    test.write_text(header + ''.join(f'sram,4,{h},{1-h*.15+.01},1,27,0,100,8.273\n' for h in range(5)))
    lut = VoltageLUT(train, sample_path=test, enforce_rails=True)
    h = np.arange(5)
    np.testing.assert_array_equal(lut.lower(h, 4, np.arange(1,5), np.random.default_rng(1)), h)
    import pytest
    with pytest.raises(ValueError, match='seeds overlap'):
        VoltageLUT(train, sample_path=train)
