-- Drop lineitem's composite primary key: "we never look up by (orderkey, linenumber)".
-- Demo PR: the plan-check gate should flag this.
ALTER TABLE lineitem DROP CONSTRAINT lineitem_pkey;
