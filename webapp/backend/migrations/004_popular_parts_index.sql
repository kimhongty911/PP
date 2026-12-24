-- The catalogue page shows the most popular parts first. With 100,000 parts it had to sort all of them for
-- every page (0.3 to 0.5 seconds); with this index it reads only the parts it shows.
CREATE INDEX ix_part_popular ON part (is_active, rating_count DESC);
