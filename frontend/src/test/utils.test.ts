import { describe, expect, it } from 'vitest';
import { findRangeOverlaps, fmt, formatTimestamp, pct, rangePair, shortHash } from '../utils';

describe('formatting helpers', () => {
  it('formats numeric values and rejects non-finite values', () => {
    expect(fmt(1.23456, 3)).toBe('1.235');
    expect(fmt(null)).toBe('—');
    expect(fmt(undefined)).toBe('—');
    expect(fmt(Number.NaN)).toBe('—');
    expect(fmt(Number.POSITIVE_INFINITY)).toBe('—');
    expect(pct(0.98765, 1)).toBe('98.8%');
    expect(pct(null)).toBe('—');
  });

  it('formats timestamps and hashes defensively', () => {
    expect(shortHash('abcdef1234567890')).toBe('abcdef123456…');
    expect(shortHash('short')).toBe('short');
    expect(shortHash(null)).toBe('—');
    expect(formatTimestamp('')).toBe('—');
    expect(formatTimestamp('not a date')).toBe('not a date');
    expect(formatTimestamp('2026-01-02T03:04:05Z')).not.toBe('—');
  });
});

describe('range parsing and overlap warnings', () => {
  it('parses numeric ranges with hyphen or en dash', () => {
    expect(rangePair('0.035-0.090')).toEqual([0.035, 0.09]);
    expect(rangePair(' 1 – 2.5 ')).toEqual([1, 2.5]);
    expect(rangePair('0.09-0.03')).toBeNull();
    expect(rangePair('-1-2')).toBeNull();
    expect(rangePair('abc')).toBeNull();
    expect(rangePair('')).toBeNull();
  });

  it('reports overlapping ranges without flagging separated ones', () => {
    expect(
      findRangeOverlaps([
        { name: 'Normal', text: '0.035-0.090' },
        { name: 'Early loose', text: '0.075-0.160' },
      ]),
    ).toEqual(['Normal and Early loose both include 0.075–0.090 Ω.']);
    expect(
      findRangeOverlaps([
        { name: 'Normal', text: '0.01-0.02' },
        { name: 'Severe loose', text: '0.35-0.60' },
      ]),
    ).toEqual([]);
    expect(
      findRangeOverlaps([
        { name: 'Normal', text: '0.01-0.02' },
        { name: 'Invalid', text: 'bad' },
      ]),
    ).toEqual([]);
  });
});
