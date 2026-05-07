"""Reset stuck local-vision processing jobs.

When the local-vision worker dies mid-job, products stay in `processing`
state with a stale lease. The watchdog should reclaim them but if both
worker AND watchdog are down, they sit forever. This script forces
all `processing` entries back to `pending` so any restarted worker can
re-claim them immediately.
"""
import asyncio, sys, argparse
sys.path.insert(0, ".")
from app.database import get_db_context
from sqlalchemy import text

async def main(execute=False):
    async with get_db_context() as db:
        # Count wedged
        r = await db.execute(text("""
          SELECT COUNT(*) FROM products
          WHERE ai_analysis->'local_vision'->>'state' = 'processing'
        """))
        wedged = r.scalar()
        print(f"Stuck processing rows: {wedged}")

        # Show worst offenders (oldest leases)
        r = await db.execute(text("""
          SELECT slug,
                 ai_analysis->'local_vision'->>'worker_name' AS worker,
                 ai_analysis->'local_vision'->>'leased_at' AS leased,
                 NOW() - (ai_analysis->'local_vision'->>'leased_at')::timestamptz AS age
          FROM products
          WHERE ai_analysis->'local_vision'->>'state' = 'processing'
          ORDER BY (ai_analysis->'local_vision'->>'leased_at')::timestamptz ASC
          LIMIT 10
        """))
        print("\nOldest leases:")
        for row in r:
            print(f"  age={row[3]} worker={row[1]} {row[0][:60]}")

        if not execute:
            print("\n(dry-run; pass --execute 1 to reset)")
            return

        # Reset state to pending. Also clear lease fields.
        await db.execute(text("""
          UPDATE products
          SET ai_analysis = jsonb_set(
                jsonb_set(
                  jsonb_set(
                    jsonb_set(ai_analysis::jsonb,
                      '{local_vision, state}', '"pending"'),
                    '{local_vision, leased_at}', 'null'),
                  '{local_vision, lease_expires_at}', 'null'),
                '{local_vision, worker_name}', 'null'),
              updated_at = NOW()
          WHERE ai_analysis->'local_vision'->>'state' = 'processing'
        """))
        await db.commit()
        print(f"\n✓ Reset {wedged} rows to 'pending'.")

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--execute", type=int, default=0)
    args = p.parse_args()
    asyncio.run(main(execute=bool(args.execute)))
