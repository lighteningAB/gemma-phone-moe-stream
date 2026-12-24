#!/usr/bin/env python3
"""One line per test from the JUnit XML of ./gradlew :engine-core:testDebugUnitTest :engine-service:testDebugUnitTest.
usage: junit-summary.py HEADER [XML]   (default XML: android/engine-{core,service}/build/test-results/testDebugUnitTest/TEST-*.xml)"""
import glob, os, sys, xml.etree.ElementTree as ET
root = os.path.join(os.path.dirname(os.path.abspath(__file__)), '../../../..')
files = sys.argv[2:] or sorted(
    glob.glob(os.path.join(root, 'android/engine-core/build/test-results/testDebugUnitTest/TEST-*.xml'))
    + glob.glob(os.path.join(root, 'android/engine-service/build/test-results/testDebugUnitTest/TEST-*.xml'))
)
for f in files:
    s = ET.parse(f).getroot()
    print(f"{s.get('name').split('.')[-1]} ({sys.argv[1]}): tests={s.get('tests')} failures={s.get('failures')} errors={s.get('errors')}")
    for c in s.findall('testcase'):
        bad = c.find('failure') if c.find('failure') is not None else c.find('error')
        msg = '' if bad is None else '  -- ' + (bad.get('message') or bad.get('type') or '').replace('\n', ' ')[:160]
        print(f"{'FAIL' if bad is not None else 'ok  '} {c.get('name')}{msg}")
